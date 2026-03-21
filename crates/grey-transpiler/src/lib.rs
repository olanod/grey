//! RISC-V ELF to JAM PVM transpiler.
//!
//! Converts RISC-V rv32em/rv64em ELF binaries into PVM program blobs
//! suitable for execution by the Grey PVM (Appendix A of the Gray Paper).
//!
//! Also provides utilities to hand-assemble PVM programs directly.

pub mod elf;
pub mod riscv;
pub mod emitter;
pub mod assembler;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum TranspileError {
    #[error("ELF parse error: {0}")]
    ElfParse(String),
    #[error("unsupported RISC-V instruction at offset {offset:#x}: {detail}")]
    UnsupportedInstruction { offset: usize, detail: String },
    #[error("unsupported relocation: {0}")]
    UnsupportedRelocation(String),
    #[error("register mapping error: RISC-V register {0} has no PVM equivalent")]
    RegisterMapping(u8),
    #[error("code too large: {0} bytes")]
    CodeTooLarge(usize),
    #[error("invalid section: {0}")]
    InvalidSection(String),
}

/// Path to the pre-compiled sample service ELF.
pub const SAMPLE_SERVICE_ELF_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../services/sample-service/target/riscv32im-unknown-none-elf/release/sample-service"
);

/// Path to the pre-compiled pixels service ELF.
pub const PIXELS_SERVICE_ELF_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../services/pixels-service/target/riscv32im-unknown-none-elf/release/pixels-service"
);

/// Path to the pre-compiled pixels authorizer ELF.
pub const PIXELS_AUTHORIZER_ELF_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../services/pixels-authorizer/target/riscv32im-unknown-none-elf/release/pixels-authorizer"
);

/// Transpile a RISC-V ELF binary into a PVM standard program blob.
///
/// The ELF must target rv32em or rv64em with no_std.
/// Returns the complete blob ready for `initialize_program()`.
pub fn transpile_elf(elf_data: &[u8]) -> Result<Vec<u8>, TranspileError> {
    let elf = elf::Elf::parse(elf_data)?;
    let mut ctx = riscv::TranslationContext::new(elf.is_64bit);

    // Reserve 5 bytes for dispatch header (jump to entry point).
    // The ELF entry point may not be at the start of .text, so we
    // emit a jump from pc=0 to the translated entry point.
    let header_size = 5u32;
    for _ in 0..header_size {
        ctx.code.push(0);
        ctx.bitmask.push(0);
    }
    ctx.bitmask[0] = 1; // jump at byte 0 is an instruction start

    for section in &elf.code_sections {
        ctx.translate_section(&section.data, section.address)?;
    }

    // Resolve entry point to PVM offset
    let entry_pvm = ctx.address_map.get(&elf.entry_point)
        .copied()
        .ok_or_else(|| TranspileError::InvalidSection(
            format!("entry point at {:#x} not in translated code", elf.entry_point)
        ))?;

    // Patch dispatch header: jump to entry point at byte 0
    ctx.code[0] = 40; // jump opcode
    let entry_rel = entry_pvm as i32; // pc=0, so relative offset = absolute
    ctx.code[1..5].copy_from_slice(&entry_rel.to_le_bytes());

    // Build function pointer map and patch data sections.
    // RISC-V binaries store function pointers in .rodata (vtables) and .data.
    // These contain RISC-V addresses that must be converted to PVM jump table
    // addresses for `jump_ind` to work correctly.
    let fn_map = ctx.build_function_pointer_map();
    let mut ro_data = elf.ro_data;
    let mut rw_data = elf.rw_data;
    let patched = patch_function_pointers(&mut ro_data, &fn_map)
        + patch_function_pointers(&mut rw_data, &fn_map);
    if patched > 0 {
        tracing::debug!("patched {} function pointers in data sections", patched);
    }

    Ok(emitter::build_standard_program(
        &ro_data,
        &rw_data,
        elf.heap_pages,
        elf.stack_size,
        &ctx.code,
        &ctx.bitmask,
        &ctx.jump_table,
    ))
}

/// Scan a data section for u32 values matching RISC-V code addresses
/// and replace them with PVM jump table addresses.
fn patch_function_pointers(
    data: &mut [u8],
    fn_map: &std::collections::HashMap<u64, u32>,
) -> usize {
    let mut count = 0;
    // Scan at 4-byte aligned offsets (function pointers are always aligned)
    let mut offset = 0;
    while offset + 4 <= data.len() {
        let val = u32::from_le_bytes([
            data[offset], data[offset + 1], data[offset + 2], data[offset + 3],
        ]);
        if let Some(&jt_addr) = fn_map.get(&(val as u64)) {
            data[offset..offset + 4].copy_from_slice(&jt_addr.to_le_bytes());
            count += 1;
        }
        offset += 4;
    }
    count
}

/// Transpile a RISC-V ELF binary into a JAM service PVM blob.
///
/// A JAM service has two entry points:
/// - PC=0: refine (called via `_start` / `refine` symbol)
/// - PC=5: accumulate (called via `accumulate` symbol)
///
/// The generated PVM code has a dispatch header:
/// - Bytes 0-4: `jump <refine_code>` (opcode 40 + 4-byte target)
/// - Bytes 5-9: `jump <accumulate_code>` (opcode 40 + 4-byte target)
/// - Bytes 10+: translated RISC-V code
///
/// The ELF must export `refine` (or `_start`) and `accumulate` symbols.
pub fn transpile_elf_service(elf_data: &[u8]) -> Result<Vec<u8>, TranspileError> {
    let elf = elf::Elf::parse(elf_data)?;

    // Find entry point symbols
    let refine_addr = elf.symbol_address("refine")
        .or_else(|| elf.symbol_address("_start"))
        .ok_or_else(|| TranspileError::InvalidSection(
            "no 'refine' or '_start' symbol found".into()
        ))?;

    let accumulate_addr = elf.symbol_address("accumulate")
        .ok_or_else(|| TranspileError::InvalidSection(
            "no 'accumulate' symbol found".into()
        ))?;

    let mut ctx = riscv::TranslationContext::new(elf.is_64bit);

    // Reserve 10 bytes for dispatch header (2 x jump instructions)
    let header_size = 10u32;
    for _ in 0..header_size {
        ctx.code.push(0);
        ctx.bitmask.push(0);
    }
    ctx.bitmask[0] = 1; // jump at byte 0
    ctx.bitmask[5] = 1; // jump at byte 5

    for section in &elf.code_sections {
        ctx.translate_section(&section.data, section.address)?;
    }

    // Resolve entry points to PVM offsets
    let refine_pvm = ctx.address_map.get(&refine_addr)
        .copied()
        .ok_or_else(|| TranspileError::InvalidSection(
            format!("refine symbol at {:#x} not in translated code", refine_addr)
        ))?;

    let accumulate_pvm = ctx.address_map.get(&accumulate_addr)
        .copied()
        .ok_or_else(|| TranspileError::InvalidSection(
            format!("accumulate symbol at {:#x} not in translated code", accumulate_addr)
        ))?;

    // Patch dispatch header: jump to refine at byte 0, jump to accumulate at byte 5
    // PVM jump offset is PC-relative: target = pc + imm, so imm = target - pc
    ctx.code[0] = 40; // jump opcode
    let refine_rel = (refine_pvm as i32) - 0; // pc=0
    ctx.code[1..5].copy_from_slice(&refine_rel.to_le_bytes());

    ctx.code[5] = 40; // jump opcode
    let acc_rel = (accumulate_pvm as i32) - 5; // pc=5
    ctx.code[6..10].copy_from_slice(&acc_rel.to_le_bytes());

    Ok(emitter::build_standard_program(
        &elf.ro_data,
        &elf.rw_data,
        elf.heap_pages,
        elf.stack_size,
        &ctx.code,
        &ctx.bitmask,
        &ctx.jump_table,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_sample_elf() -> Vec<u8> {
        std::fs::read(SAMPLE_SERVICE_ELF_PATH)
            .expect("sample service ELF not found — run: cd services/sample-service && cargo build --release --target riscv32im-unknown-none-elf")
    }

    #[test]
    fn test_elf_parse_sample_service() {
        let elf_data = load_sample_elf();
        let elf = elf::Elf::parse(&elf_data).unwrap();
        assert!(!elf.is_64bit);
        assert!(!elf.code_sections.is_empty());

        let refine = elf.symbol_address("refine");
        let accumulate = elf.symbol_address("accumulate");
        assert!(refine.is_some(), "refine symbol not found");
        assert!(accumulate.is_some(), "accumulate symbol not found");
    }

    #[test]
    fn test_transpile_sample_service() {
        let elf_data = load_sample_elf();
        let blob = transpile_elf_service(&elf_data).unwrap();
        assert!(!blob.is_empty());

        let pvm = javm::program::initialize_program(&blob, &[], 10_000);
        assert!(pvm.is_some(), "transpiled service blob should be loadable by PVM");
    }

    #[test]
    fn test_transpiled_service_refine_halts() {
        let elf_data = load_sample_elf();
        let blob = transpile_elf_service(&elf_data).unwrap();

        let mut pvm = javm::program::initialize_program(&blob, &[], 10_000)
            .expect("blob should be loadable");

        let (result, _gas) = pvm.run();
        assert_eq!(result, javm::vm::ExitReason::Halt,
            "refine should halt; got {:?}", result);
    }

    #[test]
    fn test_transpiled_service_accumulate_host_write() {
        let elf_data = load_sample_elf();
        let blob = transpile_elf_service(&elf_data).unwrap();

        let mut pvm = javm::program::initialize_program(&blob, &[], 10_000)
            .expect("blob should be loadable");
        pvm.pc = 5;

        let (result, _gas) = pvm.run();
        match result {
            javm::vm::ExitReason::HostCall(id) => {
                assert_eq!(id, 4, "expected host_write (ID=4), got ID={}", id);
            }
            other => panic!("expected HostCall(4), got {:?}", other),
        }
    }
}
