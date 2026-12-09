/*
 * RustMC / GenMC -- Native Execution Instrumentation Pass.
 *
 * Transforms an LLVM Module for native x86_64 execution under GenMC's
 * stateless model checker:
 *   - Lowers thread_local globals to per-fiber TLS slots
 *   - Rewrites escaping AllocaInsts to frame-scoped __genmc_alloca calls
 *     (leaving strictly intra-function non-escaping allocas on the native stack)
 *   - Replaces potentially shared loads/stores/cmpxchg/atomicrmw/fences and
 *     memory intrinsics with calls to the native GenMC runtime
 *   - Intercepts Rust panics (rust_begin_unwind) and abort/trap
 *   - Emits global/function descriptor tables and an entry wrapper for ORC JIT
 */

#ifndef __NATIVE_INSTRUMENT_PASS_HPP__
#define __NATIVE_INSTRUMENT_PASS_HPP__

#include <llvm/IR/Module.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct NativeGlobalDesc {
	void *addr;
	uint64_t size;
	uint64_t tlsOffset;
	const char *name;
	uint8_t isConst;
	uint8_t isTlsInit;
	uint8_t isInternal;
	uint8_t pad[5];
};
static_assert(sizeof(NativeGlobalDesc) == 40, "NativeGlobalDesc layout mismatch");

struct NativeFuncDesc {
	void *addr;
	const char *name;
};
static_assert(sizeof(NativeFuncDesc) == 16, "NativeFuncDesc layout mismatch");

struct NativeInstrumentMeta {
	uint64_t tlsBlockSize = 0;
	std::vector<std::pair<int, std::string>> locTable; /* locId -> (line, file) */
	std::unordered_map<std::string, std::string> entryWrapperMap; /* entryFun -> wrapperSym */
};

/* Instruments M in-place for native execution supporting one or more entry functions. */
NativeInstrumentMeta instrumentModuleForNative(llvm::Module &M,
					       const std::vector<std::string> &entryFunNames);

inline NativeInstrumentMeta instrumentModuleForNative(llvm::Module &M,
						      const std::string &entryFunName)
{
	return instrumentModuleForNative(M, std::vector<std::string>{entryFunName});
}

#endif /* __NATIVE_INSTRUMENT_PASS_HPP__ */
