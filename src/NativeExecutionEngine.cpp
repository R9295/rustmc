/*
 * RustMC / GenMC -- Native Execution Engine (LLVM ORC JIT + Cooperative Fibers).
 */

#include "NativeExecutionEngine.hpp"
#include "Error.hpp"
#include "EventLabel.hpp"
#include "GenMCDriver.hpp"
#include "Static/LLVMModule.hpp"

#include <llvm/Demangle/Demangle.h>
#include <llvm/ExecutionEngine/Orc/AbsoluteSymbols.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>
#include <llvm/Transforms/IPO/Internalize.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sys/mman.h>

using namespace llvm;

/* Active native engine for the current OS thread (each GenMCDriver runs on one OS thread) */
static thread_local NativeExecutionEngine *gActiveEngine = nullptr;

/* ============================================================================
 * x86_64 Cooperative Fiber Context Switch (System V AMD64 ABI)
 * ============================================================================ */

extern "C" void genmc_fiber_switch(FiberContext *from, FiberContext *to);
extern "C" void genmc_fiber_trampoline();

#if defined(__x86_64__)
__asm__(
	".text\n"
	".p2align 4\n"
	".globl genmc_fiber_switch\n"
	".type genmc_fiber_switch, @function\n"
	"genmc_fiber_switch:\n"
	"    movq %rsp, 0(%rdi)\n"
	"    movq %rbx, 8(%rdi)\n"
	"    movq %rbp, 16(%rdi)\n"
	"    movq %r12, 24(%rdi)\n"
	"    movq %r13, 32(%rdi)\n"
	"    movq %r14, 40(%rdi)\n"
	"    movq %r15, 48(%rdi)\n"
	"    stmxcsr 56(%rdi)\n"
	"    fnstcw 60(%rdi)\n"
	"    movq 0(%rsi), %rsp\n"
	"    movq 8(%rsi), %rbx\n"
	"    movq 16(%rsi), %rbp\n"
	"    movq 24(%rsi), %r12\n"
	"    movq 32(%rsi), %r13\n"
	"    movq 40(%rsi), %r14\n"
	"    movq 48(%rsi), %r15\n"
	"    ldmxcsr 56(%rsi)\n"
	"    fldcw 60(%rsi)\n"
	"    ret\n"
	".size genmc_fiber_switch, .-genmc_fiber_switch\n"
);
#else
#error "NativeExecutionEngine cooperative fibers currently require x86_64"
#endif

extern "C" void genmc_fiber_trampoline()
{
	gActiveEngine->fiberEntry();
	__builtin_unreachable();
}

/* ============================================================================
 * C ABI Trampolines Exported to JIT-Compiled Guest Code
 * ============================================================================ */

extern "C" {

static uint64_t __genmc_rt_load(void *ptr, uint32_t size, int ord, int atype, uint32_t locId,
				int allowUninit)
{
	return gActiveEngine->rtLoad(ptr, size, ord, atype, locId, allowUninit != 0);
}

static void __genmc_rt_load_bytes(void *ptr, void *outBuf, uint64_t size, int ord, uint32_t locId,
				  int allowUninit)
{
	gActiveEngine->rtLoadBytes(ptr, outBuf, size, ord, locId, allowUninit != 0);
}

static void __genmc_rt_store(void *ptr, uint64_t val, uint32_t size, int ord, int atype,
			     uint32_t locId)
{
	gActiveEngine->rtStore(ptr, val, size, ord, atype, locId);
}

static void __genmc_rt_store_bytes(void *ptr, const void *inBuf, uint64_t size, int ord,
				   uint32_t locId)
{
	gActiveEngine->rtStoreBytes(ptr, inBuf, size, ord, locId);
}

static uint64_t __genmc_rt_cmpxchg(void *ptr, uint64_t cmpVal, uint64_t newVal, uint32_t size,
				   int succOrd, int failOrd, int atype, uint8_t *okOut,
				   uint32_t locId)
{
	return gActiveEngine->rtCmpXchg(ptr, cmpVal, newVal, size, succOrd, failOrd, atype, okOut,
					locId);
}

static uint64_t __genmc_rt_atomicrmw(void *ptr, uint64_t val, uint32_t size, int op, int ord,
				     int atype, uint32_t locId)
{
	return gActiveEngine->rtAtomicRMW(ptr, val, size, op, ord, atype, locId, 0);
}

static uint64_t __genmc_rt_atomicrmw_attr(void *ptr, uint64_t val, uint32_t size, int op, int ord,
					  int atype, uint32_t locId, uint32_t wattr)
{
	return gActiveEngine->rtAtomicRMW(ptr, val, size, op, ord, atype, locId, wattr);
}

static void __genmc_rt_noop_thread_enter()
{
	gActiveEngine->rtNoopThreadEnter();
}

static void __genmc_rt_noop_thread_exit()
{
	gActiveEngine->rtNoopThreadExit();
}

static void __genmc_rt_fence(int ord, uint32_t locId)
{
	gActiveEngine->rtFence(ord, locId);
}

static void *__genmc_rt_memcpy(void *dst, const void *src, uint64_t len, uint32_t locId)
{
	return gActiveEngine->rtMemcpy(dst, src, len, locId);
}

static void *__genmc_rt_memmove(void *dst, const void *src, uint64_t len, uint32_t locId)
{
	return gActiveEngine->rtMemmove(dst, src, len, locId);
}

static void *__genmc_rt_memset(void *dst, uint8_t val, uint64_t len, uint32_t locId)
{
	return gActiveEngine->rtMemset(dst, val, len, locId);
}

static void *__genmc_rt_memcpy_libc(void *dst, const void *src, uint64_t len)
{
	return gActiveEngine->rtMemcpy(dst, src, len, 0);
}

static void *__genmc_rt_memmove_libc(void *dst, const void *src, uint64_t len)
{
	return gActiveEngine->rtMemmove(dst, src, len, 0);
}

static void *__genmc_rt_memset_libc(void *dst, int val, uint64_t len)
{
	return gActiveEngine->rtMemset(dst, static_cast<uint8_t>(val), len, 0);
}

static int __genmc_rt_bcmp(const void *s1, const void *s2, size_t n)
{
	const auto *a = static_cast<const uint8_t *>(s1);
	const auto *b = static_cast<const uint8_t *>(s2);
	for (size_t i = 0; i < n; ++i) {
		uint8_t va = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<uint8_t *>(a + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		uint8_t vb = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<uint8_t *>(b + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		if (va != vb)
			return static_cast<int>(va) - static_cast<int>(vb);
	}
	return 0;
}

static void *__genmc_rt_memchr(const void *s, int c, size_t n)
{
	const auto *p = static_cast<const uint8_t *>(s);
	uint8_t target = static_cast<uint8_t>(c);
	for (size_t i = 0; i < n; ++i) {
		uint8_t v = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<uint8_t *>(p + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		if (v == target)
			return const_cast<uint8_t *>(p + i);
	}
	return nullptr;
}

static void *__genmc_rt_memrchr(const void *s, int c, size_t n)
{
	const auto *p = static_cast<const uint8_t *>(s);
	uint8_t target = static_cast<uint8_t>(c);
	for (size_t i = n; i > 0; --i) {
		uint8_t v = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<uint8_t *>(p + i - 1), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		if (v == target)
			return const_cast<uint8_t *>(p + i - 1);
	}
	return nullptr;
}

static int __genmc_rt_strcmp(const char *s1, const char *s2)
{
	for (size_t i = 0;; ++i) {
		uint8_t va = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<char *>(s1 + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		uint8_t vb = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<char *>(s2 + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		if (va != vb || va == 0)
			return static_cast<int>(va) - static_cast<int>(vb);
	}
}

static int __genmc_rt_strncmp(const char *s1, const char *s2, size_t n)
{
	for (size_t i = 0; i < n; ++i) {
		uint8_t va = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<char *>(s1 + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		uint8_t vb = static_cast<uint8_t>(
			gActiveEngine->rtLoad(const_cast<char *>(s2 + i), 1, 0,
					      static_cast<int>(AType::Unsigned), 0));
		if (va != vb || va == 0)
			return static_cast<int>(va) - static_cast<int>(vb);
	}
	return 0;
}

static void *__genmc_rt_realloc(void *ptr, uint64_t newSize)
{
	return gActiveEngine->rtRealloc(ptr, newSize);
}

static uint64_t __genmc_rt_frame_enter()
{
	return gActiveEngine->rtFrameEnter();
}

static void __genmc_rt_frame_exit(uint64_t mark)
{
	gActiveEngine->rtFrameExit(mark);
}

static void *__genmc_rt_alloca(uint64_t size, uint64_t align, uint32_t locId)
{
	return gActiveEngine->rtAlloca(size, align, locId);
}

static void *__genmc_rt_tls_addr(uint64_t offset)
{
	return gActiveEngine->rtTlsAddr(offset);
}

static void __genmc_rt_rust_panic()
{
	gActiveEngine->rtRustPanic();
}

static void __genmc_rt_abort()
{
	gActiveEngine->rtAbort();
}

static void __genmc_rt_unknown_extern()
{
	ERROR("ERROR: Tried to execute an unknown external function: <unresolved native extern>\n");
}

class UnknownExternFallbackGenerator : public orc::DefinitionGenerator {
public:
	explicit UnknownExternFallbackGenerator(std::unordered_set<std::string> allowed)
		: allowedFns(std::move(allowed))
	{}

	Error tryToGenerate(orc::LookupState & /*LS*/, orc::LookupKind /*K*/, orc::JITDylib &JD,
			    orc::JITDylibLookupFlags /*JDLookupFlags*/,
			    const orc::SymbolLookupSet &LookupSet) override
	{
		orc::SymbolMap syms;
		for (const auto &[name, flags] : LookupSet) {
			if (allowedFns.count((*name).str())) {
				syms[name] = {
					orc::ExecutorAddr::fromPtr(&__genmc_rt_unknown_extern),
					JITSymbolFlags::Exported};
			}
		}
		if (syms.empty())
			return Error::success();
		return JD.define(orc::absoluteSymbols(std::move(syms)));
	}

private:
	std::unordered_set<std::string> allowedFns;
};

/* Allocators */
static void *__genmc_verifier_malloc(uint64_t size)
{
	return gActiveEngine->rtMalloc(size, alignof(std::max_align_t), false);
}

static void *__genmc_verifier_malloc_aligned(uint64_t align, uint64_t size)
{
	return gActiveEngine->rtMalloc(size, align, false);
}

static void *__genmc_rust_alloc(uint64_t size, uint64_t align)
{
	return gActiveEngine->rtMalloc(size, align, false);
}

static void *__genmc_rust_alloc_zeroed(uint64_t size, uint64_t align)
{
	return gActiveEngine->rtMalloc(size, align, true);
}

static void *__genmc_rust_realloc(void *ptr, uint64_t oldSize, uint64_t align, uint64_t newSize)
{
	return gActiveEngine->rtRustRealloc(ptr, oldSize, align, newSize);
}

static void __genmc_rust_dealloc(void *ptr, uint64_t /*size*/, uint64_t /*align*/)
{
	gActiveEngine->rtFree(ptr);
}

static void __genmc_verifier_free(void *ptr)
{
	gActiveEngine->rtFree(ptr);
}

/* Threads */
static int32_t __genmc_verifier_thread_create(void *attr, void *fn, void *arg)
{
	return gActiveEngine->rtThreadCreate(attr, fn, arg, -1);
}

static int32_t __genmc_verifier_thread_create_symm(void *attr, void *fn, void *arg, int32_t symm)
{
	return gActiveEngine->rtThreadCreate(attr, fn, arg, symm);
}

static void *__genmc_verifier_thread_join(int64_t tid)
{
	return gActiveEngine->rtThreadJoin(tid);
}

static void __genmc_verifier_thread_exit(void *retval)
{
	gActiveEngine->rtThreadExit(retval);
}

static int32_t __genmc_verifier_thread_self()
{
	return gActiveEngine->rtThreadSelf();
}

static int32_t __genmc_verifier_atexit(void *fn)
{
	return gActiveEngine->rtAtExit(fn);
}

/* Mutexes & Barriers */
static int32_t __genmc_verifier_mutex_init(void *lock, void *attr)
{
	return gActiveEngine->rtMutexInit(lock, attr);
}

static int32_t __genmc_verifier_mutex_lock(void *lock)
{
	return gActiveEngine->rtMutexLock(lock, 4);
}

static int32_t __genmc_verifier_mutex_unlock(void *lock)
{
	return gActiveEngine->rtMutexUnlock(lock, 4);
}

static int32_t __genmc_verifier_mutex_trylock(void *lock)
{
	return gActiveEngine->rtMutexTrylock(lock, 4);
}

static int32_t __genmc_verifier_mutex_destroy(void *lock)
{
	return gActiveEngine->rtMutexDestroy(lock);
}

static uint8_t __genmc_verifier_mutex_lock_u8(void *lock)
{
	return static_cast<uint8_t>(gActiveEngine->rtMutexLock(lock, 1));
}

static uint8_t __genmc_verifier_mutex_unlock_u8(void *lock)
{
	return static_cast<uint8_t>(gActiveEngine->rtMutexUnlock(lock, 1));
}

static uint8_t __genmc_verifier_mutex_trylock_u8(void *lock)
{
	return static_cast<uint8_t>(gActiveEngine->rtMutexTrylock(lock, 1));
}

static int32_t __genmc_verifier_barrier_init(void *b, void *attr, uint32_t count)
{
	return gActiveEngine->rtBarrierInit(b, attr, count);
}

static int32_t __genmc_verifier_barrier_wait(void *b)
{
	return gActiveEngine->rtBarrierWait(b);
}

static int32_t __genmc_verifier_barrier_destroy(void *b)
{
	return gActiveEngine->rtBarrierDestroy(b);
}

/* Verification primitives */
static void __genmc_verifier_assume(int32_t cond)
{
	gActiveEngine->rtAssume(cond);
}

static void __genmc_verifier_assert_fail(const char *msg)
{
	gActiveEngine->rtAssertFail(msg);
}

static int32_t __genmc_verifier_nondet_int()
{
	return gActiveEngine->rtNondetInt();
}

static void __genmc_verifier_spin_start()
{
	gActiveEngine->rtSpinStart();
}

static void __genmc_verifier_spin_end(int32_t cond)
{
	gActiveEngine->rtSpinEnd(cond);
}

static void __genmc_verifier_loop_begin()
{
	gActiveEngine->rtLoopBegin();
}

static int32_t __genmc_verifier_opt_begin()
{
	return gActiveEngine->rtOptBegin();
}

static void __genmc_verifier_faiZNE_spin_end()
{
	gActiveEngine->rtFaiZNESpinEnd();
}

static void __genmc_verifier_lockZNE_spin_end()
{
	gActiveEngine->rtLockZNESpinEnd();
}

static void __genmc_verifier_kill_thread(int32_t cond)
{
	gActiveEngine->rtKillThread(cond);
}

static void __genmc_verifier_annotate_noop(uint64_t) {}

static void __genmc_verifier_sha256_compress(void *statePtr, const void *blocksPtr,
					     uint64_t numBlocks)
{
	static constexpr uint32_t K[64] = {
		0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
		0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
		0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
		0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
		0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
		0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
		0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
		0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
		0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
		0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
		0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
	};
	if (numBlocks == 0)
		return;
	auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32 - n)); };
	uint32_t state[8];
	gActiveEngine->rtLoadBytes(statePtr, state, 32, 0, 0);
	const auto *base = static_cast<const uint8_t *>(blocksPtr);
	for (uint64_t b = 0; b < numBlocks; ++b) {
		uint8_t blk[64];
		gActiveEngine->rtLoadBytes(const_cast<uint8_t *>(base + b * 64), blk, 64, 0, 0);
		uint32_t w[64];
		for (size_t i = 0; i < 16; ++i) {
			w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
			       ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
		}
		for (size_t i = 16; i < 64; ++i) {
			uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
			uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = state[0], b0 = state[1], c = state[2], d = state[3];
		uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
		for (size_t i = 0; i < 64; ++i) {
			uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
			uint32_t ch = (e & f) ^ ((~e) & g);
			uint32_t temp1 = h + S1 + ch + K[i] + w[i];
			uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
			uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
			uint32_t temp2 = S0 + maj;
			h = g; g = f; f = e; e = d + temp1;
			d = c; c = b0; b0 = a; a = temp1 + temp2;
		}
		state[0] += a; state[1] += b0; state[2] += c; state[3] += d;
		state[4] += e; state[5] += f; state[6] += g; state[7] += h;
	}
	gActiveEngine->rtStoreBytes(statePtr, state, 32, 0, 0);
}

static void nativeBlake3CompressPre(uint32_t state[16], const uint32_t cv[8],
				    const uint8_t block[64], uint8_t blockLen, uint64_t counter,
				    uint8_t flags)
{
	static constexpr uint32_t IV[8] = {
		0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
		0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
	};
	static constexpr uint8_t MSG_SCHEDULE[7][16] = {
		{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
		{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
		{3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
		{10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
		{12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
		{9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
		{11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
	};
	auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32 - n)); };
	auto g = [&](size_t a, size_t b, size_t c, size_t d, uint32_t mx, uint32_t my) {
		state[a] = state[a] + state[b] + mx;
		state[d] = rotr(state[d] ^ state[a], 16);
		state[c] = state[c] + state[d];
		state[b] = rotr(state[b] ^ state[c], 12);
		state[a] = state[a] + state[b] + my;
		state[d] = rotr(state[d] ^ state[a], 8);
		state[c] = state[c] + state[d];
		state[b] = rotr(state[b] ^ state[c], 7);
	};
	uint32_t m[16];
	for (size_t i = 0; i < 16; ++i) {
		m[i] = (uint32_t)block[i * 4] | ((uint32_t)block[i * 4 + 1] << 8) |
		       ((uint32_t)block[i * 4 + 2] << 16) | ((uint32_t)block[i * 4 + 3] << 24);
	}
	for (size_t i = 0; i < 8; ++i)
		state[i] = cv[i];
	state[8] = IV[0]; state[9] = IV[1]; state[10] = IV[2]; state[11] = IV[3];
	state[12] = (uint32_t)counter;
	state[13] = (uint32_t)(counter >> 32);
	state[14] = (uint32_t)blockLen;
	state[15] = (uint32_t)flags;
	for (size_t r = 0; r < 7; ++r) {
		const uint8_t *s = MSG_SCHEDULE[r];
		g(0, 4, 8, 12, m[s[0]], m[s[1]]);
		g(1, 5, 9, 13, m[s[2]], m[s[3]]);
		g(2, 6, 10, 14, m[s[4]], m[s[5]]);
		g(3, 7, 11, 15, m[s[6]], m[s[7]]);
		g(0, 5, 10, 15, m[s[8]], m[s[9]]);
		g(1, 6, 11, 12, m[s[10]], m[s[11]]);
		g(2, 7, 8, 13, m[s[12]], m[s[13]]);
		g(3, 4, 9, 14, m[s[14]], m[s[15]]);
	}
}

static void __genmc_verifier_blake3_compress_in_place(void *cvPtr, const void *blockPtr,
						      uint8_t blockLen, uint64_t counter,
						      uint8_t flags)
{
	uint32_t cv[8];
	uint8_t blk[64];
	gActiveEngine->rtLoadBytes(cvPtr, cv, 32, 0, 0);
	gActiveEngine->rtLoadBytes(const_cast<void *>(blockPtr), blk, 64, 0, 0);
	uint32_t state[16];
	nativeBlake3CompressPre(state, cv, blk, blockLen, counter, flags);
	for (size_t i = 0; i < 8; ++i)
		cv[i] = state[i] ^ state[i + 8];
	gActiveEngine->rtStoreBytes(cvPtr, cv, 32, 0, 0);
}

static void __genmc_verifier_blake3_compress_xof(void *outPtr, const void *cvPtr,
						 const void *blockPtr, uint8_t blockLen,
						 uint64_t counter, uint8_t flags)
{
	uint32_t cv[8];
	uint8_t blk[64];
	gActiveEngine->rtLoadBytes(const_cast<void *>(cvPtr), cv, 32, 0, 0);
	gActiveEngine->rtLoadBytes(const_cast<void *>(blockPtr), blk, 64, 0, 0);
	uint32_t state[16];
	nativeBlake3CompressPre(state, cv, blk, blockLen, counter, flags);
	for (size_t i = 0; i < 8; ++i) {
		state[i] ^= state[i + 8];
		state[i + 8] ^= cv[i];
	}
	uint8_t out[64];
	for (size_t i = 0; i < 16; ++i) {
		out[i * 4] = (uint8_t)(state[i] & 0xFFu);
		out[i * 4 + 1] = (uint8_t)((state[i] >> 8) & 0xFFu);
		out[i * 4 + 2] = (uint8_t)((state[i] >> 16) & 0xFFu);
		out[i * 4 + 3] = (uint8_t)((state[i] >> 24) & 0xFFu);
	}
	gActiveEngine->rtStoreBytes(outPtr, out, 64, 0, 0);
}

static const uint8_t (*getNativeGf256MulTable())[256]
{
	static uint8_t table[256][256];
	static bool init = false;
	if (!init) {
		uint8_t logTable[256] = {};
		uint8_t expTable[510] = {};
		unsigned b = 1;
		for (unsigned log = 0; log < 255; ++log) {
			logTable[b] = (uint8_t)log;
			b <<= 1;
			if (b >= 256)
				b = (b - 256) ^ 29u;
		}
		for (unsigned i = 1; i < 256; ++i) {
			unsigned l = logTable[i];
			expTable[l] = (uint8_t)i;
			expTable[l + 255] = (uint8_t)i;
		}
		for (unsigned a = 0; a < 256; ++a)
			for (unsigned c = 0; c < 256; ++c)
				table[a][c] = (a == 0 || c == 0)
						      ? 0
						      : expTable[(unsigned)logTable[a] +
								 (unsigned)logTable[c]];
		init = true;
	}
	return table;
}

static void __genmc_verifier_gf256_mul_slice(uint8_t coeff, const void *inPtr, uint64_t inLen,
					     void *outPtr, uint64_t outLen)
{
	BUG_ON(inLen != outLen);
	if (inLen == 0)
		return;
	std::vector<uint8_t> outBuf(inLen, 0);
	if (coeff != 0) {
		std::vector<uint8_t> inBuf(inLen);
		gActiveEngine->rtLoadBytes(const_cast<void *>(inPtr), inBuf.data(), inLen, 0, 0);
		const uint8_t *row = getNativeGf256MulTable()[coeff];
		for (uint64_t i = 0; i < inLen; ++i)
			outBuf[i] = row[inBuf[i]];
	}
	gActiveEngine->rtStoreBytes(outPtr, outBuf.data(), inLen, 0, 0);
}

static void __genmc_verifier_gf256_mul_slice_xor(uint8_t coeff, const void *inPtr, uint64_t inLen,
						 void *outPtr, uint64_t outLen)
{
	BUG_ON(inLen != outLen);
	if (inLen == 0 || coeff == 0)
		return;
	std::vector<uint8_t> inBuf(inLen);
	std::vector<uint8_t> outBuf(inLen);
	gActiveEngine->rtLoadBytes(const_cast<void *>(inPtr), inBuf.data(), inLen, 0, 0);
	gActiveEngine->rtLoadBytes(outPtr, outBuf.data(), inLen, 0, 0);
	const uint8_t *row = getNativeGf256MulTable()[coeff];
	for (uint64_t i = 0; i < inLen; ++i)
		outBuf[i] ^= row[inBuf[i]];
	gActiveEngine->rtStoreBytes(outPtr, outBuf.data(), inLen, 0, 0);
}

static void *__genmc_verifier_hazptr_alloc()
{
	return gActiveEngine->rtHazptrAlloc();
}

static void __genmc_verifier_hazptr_protect(void *hp, void *ptr)
{
	gActiveEngine->rtHazptrProtect(hp, ptr);
}

static void __genmc_verifier_hazptr_clear(void *hp)
{
	gActiveEngine->rtHazptrClear(hp);
}

static void __genmc_verifier_hazptr_free(void *hp)
{
	gActiveEngine->rtHazptrFree(hp);
}

static void __genmc_verifier_hazptr_retire(void *ptr)
{
	gActiveEngine->rtHazptrRetire(ptr);
}

} /* extern "C" */

/* ============================================================================
 * NativeExecutionEngine Construction & ORC JIT Setup
 * ============================================================================ */

static void ensureNativeTargetInitialized()
{
	static std::once_flag once;
	std::call_once(once, []() {
		InitializeNativeTarget();
		InitializeNativeTargetAsmPrinter();
		InitializeNativeTargetAsmParser();
	});
}

std::unique_ptr<NativeExecutionEngine>
NativeExecutionEngine::create(std::unique_ptr<Module> M, std::unique_ptr<ModuleInfo> MI,
			      GenMCDriver *driver, const Config *userConf,
			      SAddrAllocator &alloctor)
{
	return std::make_unique<NativeExecutionEngine>(std::move(M), std::move(MI), driver,
						       userConf, alloctor);
}

static std::string stripDotDigits(std::string s)
{
	auto dot = s.rfind('.');
	if (dot != std::string::npos && dot + 1 < s.size()) {
		bool allDigits = true;
		for (size_t i = dot + 1; i < s.size(); ++i) {
			if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
				allDigits = false;
				break;
			}
		}
		if (allDigits)
			s.resize(dot);
	}
	return s;
}

static void stubPanicsBeforeDCE(Module &M)
{
	auto &Ctx = M.getContext();
	auto fnPanic = M.getOrInsertFunction("__genmc_rt_rust_panic",
					     FunctionType::get(Type::getVoidTy(Ctx), {}, false));
	auto fnAbort = M.getOrInsertFunction("__genmc_rt_abort",
					     FunctionType::get(Type::getVoidTy(Ctx), {}, false));
	for (auto &F : M) {
		auto rawName = F.getName().str();
		auto dem = stripDotDigits(llvm::demangle(rawName));
		bool isPanic = (rawName == "rust_begin_unwind" ||
				rawName.starts_with("rust_begin_unwind.") ||
				rawName == "__rust_start_panic" ||
				rawName.starts_with("__rust_start_panic.") ||
				dem == "rust_begin_unwind" ||
				dem.ends_with("::rust_begin_unwind") ||
				dem == "__rust_start_panic" ||
				dem.ends_with("::__rust_start_panic") ||
				dem == "std::panicking::panic_with_hook" ||
				dem == "core::panicking::panic_fmt");
		bool isAbort = (rawName == "abort");
		if (!isPanic && !isAbort)
			continue;
		if (!F.isDeclaration())
			F.deleteBody();
		F.setLinkage(GlobalValue::InternalLinkage);
		auto *BB = BasicBlock::Create(Ctx, "entry", &F);
		IRBuilder<> B(BB);
		B.CreateCall(isPanic ? fnPanic : fnAbort);
		B.CreateUnreachable();
	}
}

static std::shared_ptr<NativeCompiledModule> gPrebuiltNativeModule;

void NativeExecutionEngine::setPrebuiltModule(std::shared_ptr<NativeCompiledModule> mod)
{
	gPrebuiltNativeModule = std::move(mod);
}

std::shared_ptr<NativeCompiledModule> NativeExecutionEngine::getPrebuiltModule()
{
	return gPrebuiltNativeModule;
}

static void runPerTestDCE(Module &M, const std::vector<std::string> &entryFuns)
{
	stubPanicsBeforeDCE(M);

	std::unordered_set<std::string> keep(entryFuns.begin(), entryFuns.end());
	/* Keep any llvm.global_ctors targets */
	if (auto *ctorsGV = M.getNamedGlobal("llvm.global_ctors")) {
		if (!ctorsGV->isDeclaration()) {
			if (auto *arr = dyn_cast<ConstantArray>(ctorsGV->getInitializer())) {
				for (unsigned i = 0; i < arr->getNumOperands(); ++i) {
					auto *cs = dyn_cast<ConstantStruct>(arr->getOperand(i));
					if (cs && cs->getNumOperands() >= 2) {
						if (auto *cf = dyn_cast<Function>(
							    cs->getOperand(1)->stripPointerCasts()))
							keep.insert(cf->getName().str());
					}
				}
			}
		}
	}

	for (const auto &entryFun : entryFuns) {
		if (auto *F = M.getFunction(entryFun))
			F->setLinkage(GlobalValue::ExternalLinkage);
	}

	LoopAnalysisManager lam;
	FunctionAnalysisManager fam;
	CGSCCAnalysisManager cgam;
	ModuleAnalysisManager mam;
	PassBuilder pb;
	pb.registerModuleAnalyses(mam);
	pb.registerCGSCCAnalyses(cgam);
	pb.registerFunctionAnalyses(fam);
	pb.registerLoopAnalyses(lam);
	pb.crossRegisterProxies(lam, fam, cgam, mam);

	ModulePassManager mpm;
	mpm.addPass(InternalizePass([keep = std::move(keep)](const GlobalValue &GV) {
		auto name = GV.getName();
		return name.starts_with("__VERIFIER_") || name.starts_with("llvm.") ||
		       name.starts_with("__rust_") || name == "rust_begin_unwind" ||
		       name == "abort" || keep.contains(name.str());
	}));
	mpm.addPass(GlobalDCEPass());
	mpm.run(M, mam);
}

static void registerRuntimeSymbolsIntoJIT(orc::LLJIT &jit, Module &M)
{
	orc::SymbolMap syms;
	auto &es = jit.getExecutionSession();

	auto regAlways = [&](const char *name, void *addr) {
		syms[es.intern(name)] = {orc::ExecutorAddr::fromPtr(addr),
					 JITSymbolFlags::Exported};
	};
	auto regIfDecl = [&](const char *name, void *addr) {
		auto *F = M.getFunction(name);
		if (!F || F->isDeclaration()) {
			syms[es.intern(name)] = {orc::ExecutorAddr::fromPtr(addr),
						 JITSymbolFlags::Exported};
		}
	};

	/* Instrumentation hooks (always runtime-provided) */
	regAlways("__genmc_rt_load", reinterpret_cast<void *>(&__genmc_rt_load));
	regAlways("__genmc_rt_load_bytes", reinterpret_cast<void *>(&__genmc_rt_load_bytes));
	regAlways("__genmc_rt_store", reinterpret_cast<void *>(&__genmc_rt_store));
	regAlways("__genmc_rt_store_bytes", reinterpret_cast<void *>(&__genmc_rt_store_bytes));
	regAlways("__genmc_rt_cmpxchg", reinterpret_cast<void *>(&__genmc_rt_cmpxchg));
	regAlways("__genmc_rt_atomicrmw", reinterpret_cast<void *>(&__genmc_rt_atomicrmw));
	regAlways("__genmc_rt_atomicrmw_attr", reinterpret_cast<void *>(&__genmc_rt_atomicrmw_attr));
	regAlways("__genmc_rt_fence", reinterpret_cast<void *>(&__genmc_rt_fence));
	regAlways("__genmc_rt_memcpy", reinterpret_cast<void *>(&__genmc_rt_memcpy));
	regAlways("__genmc_rt_memmove", reinterpret_cast<void *>(&__genmc_rt_memmove));
	regAlways("__genmc_rt_memset", reinterpret_cast<void *>(&__genmc_rt_memset));
	regAlways("__genmc_rt_frame_enter", reinterpret_cast<void *>(&__genmc_rt_frame_enter));
	regAlways("__genmc_rt_frame_exit", reinterpret_cast<void *>(&__genmc_rt_frame_exit));
	regAlways("__genmc_rt_alloca", reinterpret_cast<void *>(&__genmc_rt_alloca));
	regAlways("__genmc_rt_tls_addr", reinterpret_cast<void *>(&__genmc_rt_tls_addr));
	regAlways("__genmc_rt_rust_panic", reinterpret_cast<void *>(&__genmc_rt_rust_panic));
	regAlways("__genmc_rt_abort", reinterpret_cast<void *>(&__genmc_rt_abort));
	regAlways("__genmc_rt_noop_thread_enter",
		  reinterpret_cast<void *>(&__genmc_rt_noop_thread_enter));
	regAlways("__genmc_rt_noop_thread_exit",
		  reinterpret_cast<void *>(&__genmc_rt_noop_thread_exit));

	/* Allocators */
	regIfDecl("__VERIFIER_malloc", reinterpret_cast<void *>(&__genmc_verifier_malloc));
	regIfDecl("__VERIFIER_malloc_aligned",
		  reinterpret_cast<void *>(&__genmc_verifier_malloc_aligned));
	regIfDecl("__VERIFIER_palloc", reinterpret_cast<void *>(&__genmc_verifier_malloc));
	regIfDecl("__VERIFIER_free", reinterpret_cast<void *>(&__genmc_verifier_free));
	regIfDecl("__rust_alloc", reinterpret_cast<void *>(&__genmc_rust_alloc));
	regIfDecl("__rust_alloc_zeroed", reinterpret_cast<void *>(&__genmc_rust_alloc_zeroed));
	regIfDecl("__rust_realloc", reinterpret_cast<void *>(&__genmc_rust_realloc));
	regIfDecl("__rust_dealloc", reinterpret_cast<void *>(&__genmc_rust_dealloc));
	regIfDecl("_Znwm", reinterpret_cast<void *>(&__genmc_verifier_malloc));
	regIfDecl("_ZdlPv", reinterpret_cast<void *>(&__genmc_verifier_free));

	/* Memory libc functions */
	regIfDecl("memcpy", reinterpret_cast<void *>(&__genmc_rt_memcpy_libc));
	regIfDecl("memmove", reinterpret_cast<void *>(&__genmc_rt_memmove_libc));
	regIfDecl("memset", reinterpret_cast<void *>(&__genmc_rt_memset_libc));
	regIfDecl("bcmp", reinterpret_cast<void *>(&__genmc_rt_bcmp));
	regIfDecl("memcmp", reinterpret_cast<void *>(&__genmc_rt_bcmp));
	regIfDecl("memchr", reinterpret_cast<void *>(&__genmc_rt_memchr));
	regIfDecl("memrchr", reinterpret_cast<void *>(&__genmc_rt_memrchr));
	regIfDecl("strcmp", reinterpret_cast<void *>(&__genmc_rt_strcmp));
	regIfDecl("strncmp", reinterpret_cast<void *>(&__genmc_rt_strncmp));
	regIfDecl("realloc", reinterpret_cast<void *>(&__genmc_rt_realloc));

	/* Threads */
	regIfDecl("__VERIFIER_thread_create",
		  reinterpret_cast<void *>(&__genmc_verifier_thread_create));
	regIfDecl("__VERIFIER_thread_create_symmetric",
		  reinterpret_cast<void *>(&__genmc_verifier_thread_create_symm));
	regIfDecl("__VERIFIER_thread_join",
		  reinterpret_cast<void *>(&__genmc_verifier_thread_join));
	regIfDecl("__VERIFIER_thread_exit",
		  reinterpret_cast<void *>(&__genmc_verifier_thread_exit));
	regIfDecl("__VERIFIER_thread_self",
		  reinterpret_cast<void *>(&__genmc_verifier_thread_self));
	regIfDecl("__VERIFIER_atexit", reinterpret_cast<void *>(&__genmc_verifier_atexit));

	/* Mutexes & Barriers */
	regIfDecl("__VERIFIER_mutex_init", reinterpret_cast<void *>(&__genmc_verifier_mutex_init));
	regIfDecl("__VERIFIER_mutex_lock", reinterpret_cast<void *>(&__genmc_verifier_mutex_lock));
	regIfDecl("__VERIFIER_mutex_unlock",
		  reinterpret_cast<void *>(&__genmc_verifier_mutex_unlock));
	regIfDecl("__VERIFIER_mutex_trylock",
		  reinterpret_cast<void *>(&__genmc_verifier_mutex_trylock));
	regIfDecl("__VERIFIER_mutex_destroy",
		  reinterpret_cast<void *>(&__genmc_verifier_mutex_destroy));
	regIfDecl("__VERIFIER_mutex_lock_u8",
		  reinterpret_cast<void *>(&__genmc_verifier_mutex_lock_u8));
	regIfDecl("__VERIFIER_mutex_unlock_u8",
		  reinterpret_cast<void *>(&__genmc_verifier_mutex_unlock_u8));
	regIfDecl("__VERIFIER_mutex_trylock_u8",
		  reinterpret_cast<void *>(&__genmc_verifier_mutex_trylock_u8));
	regIfDecl("__VERIFIER_barrier_init",
		  reinterpret_cast<void *>(&__genmc_verifier_barrier_init));
	regIfDecl("__VERIFIER_barrier_wait",
		  reinterpret_cast<void *>(&__genmc_verifier_barrier_wait));
	regIfDecl("__VERIFIER_barrier_destroy",
		  reinterpret_cast<void *>(&__genmc_verifier_barrier_destroy));

	/* Verification primitives */
	regIfDecl("__VERIFIER_assume", reinterpret_cast<void *>(&__genmc_verifier_assume));
	regIfDecl("__VERIFIER_assert_fail",
		  reinterpret_cast<void *>(&__genmc_verifier_assert_fail));
	regIfDecl("__VERIFIER_nondet_int", reinterpret_cast<void *>(&__genmc_verifier_nondet_int));
	regIfDecl("__VERIFIER_spin_start", reinterpret_cast<void *>(&__genmc_verifier_spin_start));
	regIfDecl("__VERIFIER_spin_end", reinterpret_cast<void *>(&__genmc_verifier_spin_end));
	regIfDecl("__VERIFIER_loop_begin", reinterpret_cast<void *>(&__genmc_verifier_loop_begin));
	regIfDecl("__VERIFIER_opt_begin", reinterpret_cast<void *>(&__genmc_verifier_opt_begin));
	regIfDecl("__VERIFIER_faiZNE_spin_end",
		  reinterpret_cast<void *>(&__genmc_verifier_faiZNE_spin_end));
	regIfDecl("__VERIFIER_lockZNE_spin_end",
		  reinterpret_cast<void *>(&__genmc_verifier_lockZNE_spin_end));
	regIfDecl("__VERIFIER_kill_thread",
		  reinterpret_cast<void *>(&__genmc_verifier_kill_thread));
	regIfDecl("__VERIFIER_annotate_begin",
		  reinterpret_cast<void *>(&__genmc_verifier_annotate_noop));
	regIfDecl("__VERIFIER_annotate_end",
		  reinterpret_cast<void *>(&__genmc_verifier_annotate_noop));

	/* Hazard pointers */
	regIfDecl("__VERIFIER_hazptr_alloc",
		  reinterpret_cast<void *>(&__genmc_verifier_hazptr_alloc));
	regIfDecl("__VERIFIER_hazptr_protect",
		  reinterpret_cast<void *>(&__genmc_verifier_hazptr_protect));
	regIfDecl("__VERIFIER_hazptr_clear",
		  reinterpret_cast<void *>(&__genmc_verifier_hazptr_clear));
	regIfDecl("__VERIFIER_hazptr_free",
		  reinterpret_cast<void *>(&__genmc_verifier_hazptr_free));
	regIfDecl("__VERIFIER_hazptr_retire",
		  reinterpret_cast<void *>(&__genmc_verifier_hazptr_retire));

	/* Exact pure-compute crypto & GF(2^8) intrinsics */
	regIfDecl("__VERIFIER_sha256_compress",
		  reinterpret_cast<void *>(&__genmc_verifier_sha256_compress));
	regIfDecl("__VERIFIER_blake3_compress_in_place",
		  reinterpret_cast<void *>(&__genmc_verifier_blake3_compress_in_place));
	regIfDecl("__VERIFIER_blake3_compress_xof",
		  reinterpret_cast<void *>(&__genmc_verifier_blake3_compress_xof));
	regIfDecl("__VERIFIER_gf256_mul_slice",
		  reinterpret_cast<void *>(&__genmc_verifier_gf256_mul_slice));
	regIfDecl("__VERIFIER_gf256_mul_slice_xor",
		  reinterpret_cast<void *>(&__genmc_verifier_gf256_mul_slice_xor));

	if (auto err = jit.getMainJITDylib().define(orc::absoluteSymbols(std::move(syms)))) {
		ERROR("Failed to define native runtime symbols in ORC JIT: " +
		      toString(std::move(err)) + "\n");
	}
}

std::shared_ptr<NativeCompiledModule>
NativeCompiledModule::compile(std::unique_ptr<Module> jitMod,
			      std::unique_ptr<LLVMContext> jitCtx,
			      const std::vector<std::string> &entryFuns,
			      const std::vector<std::string> &noopThreads)
{
	ensureNativeTargetInitialized();
	auto out = std::make_shared<NativeCompiledModule>();

	const bool traceTiming = std::getenv("RUSTMC_NATIVE_TIMING") != nullptr;
	auto t0 = std::chrono::steady_clock::now();
	auto logT = [&](const char *label, const Module *m = nullptr) {
		if (!traceTiming)
			return;
		auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
				  std::chrono::steady_clock::now() - t0)
				  .count();
		llvm::errs() << "[native-timing +" << ms << "ms] " << label;
		if (m) {
			size_t fns = 0, gvs = 0;
			for (const auto &F : *m)
				if (!F.isDeclaration())
					++fns;
			for (const auto &G : m->globals())
				if (!G.isDeclaration())
					++gvs;
			llvm::errs() << " (fns=" << fns << " gvs=" << gvs << ")";
		}
		llvm::errs() << "\n";
		llvm::errs().flush();
	};

	runPerTestDCE(*jitMod, entryFuns);
	logT("after runPerTestDCE", jitMod.get());

	out->meta = instrumentModuleForNative(*jitMod, entryFuns, /*forDetHV=*/false, noopThreads);
	llvm::StripDebugInfo(*jitMod);
	logT("after instrumentModuleForNative+StripDebugInfo", jitMod.get());

	auto jtmb = orc::JITTargetMachineBuilder::detectHost();
	if (!jtmb) {
		ERROR("Failed to detect host target for ORC LLJIT: " + toString(jtmb.takeError()) +
		      "\n");
	}
	jtmb->setCodeGenOptLevel(CodeGenOptLevel::None);
	auto jitExpected = orc::LLJITBuilder().setJITTargetMachineBuilder(std::move(*jtmb)).create();
	if (!jitExpected) {
		ERROR("Failed to create LLVM ORC LLJIT: " + toString(jitExpected.takeError()) +
		      "\n");
	}
	out->jit = std::move(*jitExpected);
	jitMod->setDataLayout(out->jit->getDataLayout());

	registerRuntimeSymbolsIntoJIT(*out->jit, *jitMod);

	std::unordered_set<std::string> externDeclFns;
	for (const auto &F : *jitMod) {
		if (F.isDeclaration() && !F.isIntrinsic())
			externDeclFns.insert(F.getName().str());
	}

	auto hostGen = orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
		out->jit->getDataLayout().getGlobalPrefix());
	if (!hostGen) {
		ERROR("Failed to attach host symbol generator to ORC JIT: " +
		      toString(hostGen.takeError()) + "\n");
	}
	out->jit->getMainJITDylib().addGenerator(std::move(*hostGen));
	out->jit->getMainJITDylib().addGenerator(
		std::make_unique<UnknownExternFallbackGenerator>(std::move(externDeclFns)));

	orc::ThreadSafeModule tsm(std::move(jitMod), std::move(jitCtx));
	if (auto err = out->jit->addIRModule(std::move(tsm))) {
		ERROR("Failed to add instrumented module to ORC JIT: " + toString(std::move(err)) +
		      "\n");
	}

	/* Resolve all entry wrappers */
	for (const auto &[entryName, wrapperSym] : out->meta.entryWrapperMap) {
		auto sym = out->jit->lookup(wrapperSym);
		if (!sym) {
			ERROR("Failed to compile/lookup " + wrapperSym + ": " +
			      toString(sym.takeError()) + "\n");
		}
		out->entryWrappers[entryName] = sym->toPtr<EntryWrapperFn>();
	}
	logT("after jit->lookup");

	/* Snapshot static globals & TLS template once */
	out->tlsStride = std::max<size_t>(4096, ((out->meta.tlsBlockSize + 4095) / 4096) * 4096);
	out->tlsInitTemplate.assign(out->tlsStride, 0);

	auto gvCountSym = out->jit->lookup("__genmc_global_count");
	auto gvTableSym = out->jit->lookup("__genmc_global_table");
	if (gvCountSym && gvTableSym) {
		uint64_t count = *gvCountSym->toPtr<const uint64_t *>();
		const auto *table = gvTableSym->toPtr<const NativeGlobalDesc *>();
		out->staticGlobals.reserve(count);
		for (uint64_t i = 0; i < count; ++i) {
			const auto &d = table[i];
			if (!d.addr || d.size == 0)
				continue;
			if (d.isTlsInit) {
				if (d.tlsOffset + d.size <= out->tlsInitTemplate.size()) {
					std::memcpy(out->tlsInitTemplate.data() + d.tlsOffset,
						    d.addr, d.size);
				}
				continue;
			}
			StaticGlobalInfo info;
			info.start = reinterpret_cast<uintptr_t>(d.addr);
			info.end = info.start + d.size;
			info.name = d.name ? d.name : "";
			info.isConst = (d.isConst != 0);
			info.isInternal = (d.isInternal != 0);
			info.initBytes.resize(d.size);
			std::memcpy(info.initBytes.data(), d.addr, d.size);
			out->staticGlobals.push_back(std::move(info));
		}
		std::sort(out->staticGlobals.begin(), out->staticGlobals.end(),
			  [](const StaticGlobalInfo &a, const StaticGlobalInfo &b) {
				  return a.start < b.start;
			  });
	} else {
		if (!gvCountSym)
			consumeError(gvCountSym.takeError());
		if (!gvTableSym)
			consumeError(gvTableSym.takeError());
	}

	auto fnCountSym = out->jit->lookup("__genmc_func_count");
	auto fnTableSym = out->jit->lookup("__genmc_func_table");
	if (fnCountSym && fnTableSym) {
		uint64_t count = *fnCountSym->toPtr<const uint64_t *>();
		const auto *table = fnTableSym->toPtr<const NativeFuncDesc *>();
		for (uint64_t i = 0; i < count; ++i) {
			if (table[i].addr && table[i].name)
				out->funcPtrToName[table[i].addr] = table[i].name;
		}
	} else {
		if (!fnCountSym)
			consumeError(fnCountSym.takeError());
		if (!fnTableSym)
			consumeError(fnTableSym.takeError());
	}

	return out;
}

NativeExecutionEngine::NativeExecutionEngine(std::unique_ptr<Module> M,
					     std::unique_ptr<ModuleInfo> MI,
					     GenMCDriver *driver, const Config *userConf,
					     SAddrAllocator & /*alloctor*/)
	: driver(driver), userConf(userConf), MI(std::move(MI))
{
	if (gPrebuiltNativeModule &&
	    gPrebuiltNativeModule->entryWrappers.count(userConf->programEntryFun)) {
		compiled = gPrebuiltNativeModule;
	} else {
		auto jitCtx = std::make_unique<LLVMContext>();
		auto jitMod = LLVMModule::cloneModule(M, jitCtx);
		compiled = NativeCompiledModule::compile(std::move(jitMod), std::move(jitCtx),
							 {userConf->programEntryFun},
							 userConf->noopThreads);
	}

	entryWrapperFn = compiled->entryWrappers.at(userConf->programEntryFun);
	tlsStride = compiled->tlsStride;
	tlsInitTemplate = compiled->tlsInitTemplate;
	staticGlobals = compiled->staticGlobals;
	funcPtrToName = compiled->funcPtrToName;

	/* Restore all mutable static globals to clean initial state (important if
	 * multiple tests run sequentially in the same process without fork). */
	for (const auto &g : staticGlobals) {
		if (!g.isConst)
			std::memcpy(reinterpret_cast<void *>(g.start), g.initBytes.data(),
				    g.initBytes.size());
	}

	/* Allocate deterministic arenas (heap, automatic, fiber stacks, TLS) */
	allocateArenas();

	/* Create Thread 0 (main) */
	threads.clear();
	NativeThread mainThr;
	mainThr.id = 0;
	mainThr.parentId = -1;
	mainThr.startFn = reinterpret_cast<void *>(entryWrapperFn);
	mainThr.funName = userConf->programEntryFun;
	mainThr.stackBase = reinterpret_cast<void *>(stackArenaBase);
	mainThr.stackSize = FIBER_STACK_SIZE;
	threads.push_back(std::move(mainThr));
}

NativeExecutionEngine::~NativeExecutionEngine()
{
	freeArenas();
}

void NativeExecutionEngine::allocateArenas()
{
	auto mapArena = [](size_t &sizeOut, size_t preferred, size_t fallback) -> uintptr_t {
		void *p = mmap(nullptr, preferred, PROT_READ | PROT_WRITE,
			       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
		if (p != MAP_FAILED) {
			sizeOut = preferred;
			return reinterpret_cast<uintptr_t>(p);
		}
		p = mmap(nullptr, fallback, PROT_READ | PROT_WRITE,
			 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
		ERROR_ON(p == MAP_FAILED, "NativeExecutionEngine: mmap arena allocation failed!\n");
		sizeOut = fallback;
		return reinterpret_cast<uintptr_t>(p);
	};

	heapBase = mapArena(heapSize, HEAP_ARENA_SIZE, 256ULL * 1024 * 1024);
	autoBase = mapArena(autoSize, AUTO_ARENA_SIZE, 128ULL * 1024 * 1024);
	stackArenaBase =
		mapArena(stackArenaSize, MAX_THREADS * FIBER_STACK_SIZE, 64ULL * FIBER_STACK_SIZE);
	tlsArenaBase = mapArena(tlsArenaSize, MAX_THREADS * tlsStride, MAX_THREADS * tlsStride);
}

void NativeExecutionEngine::freeArenas()
{
	if (heapBase)
		munmap(reinterpret_cast<void *>(heapBase), heapSize);
	if (autoBase)
		munmap(reinterpret_cast<void *>(autoBase), autoSize);
	if (stackArenaBase)
		munmap(reinterpret_cast<void *>(stackArenaBase), stackArenaSize);
	if (tlsArenaBase)
		munmap(reinterpret_cast<void *>(tlsArenaBase), tlsArenaSize);
	heapBase = autoBase = stackArenaBase = tlsArenaBase = 0;
}

/* ============================================================================
 * Address Mapping & Static Memory Queries
 * ============================================================================ */

const StaticGlobalInfo *NativeExecutionEngine::findStaticGlobal(uintptr_t p, size_t *outIdx) const
{
	auto it = std::upper_bound(
		staticGlobals.begin(), staticGlobals.end(), p,
		[](uintptr_t addr, const StaticGlobalInfo &g) { return addr < g.start; });
	if (it == staticGlobals.begin())
		return nullptr;
	--it;
	if (p >= it->start && p < it->end) {
		if (outIdx)
			*outIdx = static_cast<size_t>(it - staticGlobals.begin());
		return &*it;
	}
	return nullptr;
}

void NativeExecutionEngine::markStaticDirty(size_t idx)
{
	if (!staticGlobals[idx].dirty && !staticGlobals[idx].isConst) {
		staticGlobals[idx].dirty = true;
		dirtyStaticIndices.push_back(idx);
	}
}

SAddr NativeExecutionEngine::ptrToSAddr(void *ptr, bool *isStaticOut, size_t *staticIdxOut) const
{
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
	if (isStaticOut)
		*isStaticOut = false;
	if (isHeapPtr(p))
		return SAddr(p - heapBase);
	if (isAutoPtr(p))
		return SAddr::createAutomatic(p - autoBase, false, false);
	size_t idx = 0;
	if (const auto *g = findStaticGlobal(p, &idx)) {
		if (isStaticOut)
			*isStaticOut = true;
		if (staticIdxOut)
			*staticIdxOut = idx;
		return SAddr::createStatic(p, false, g->isInternal);
	}
	/* Invalid / null pointer -> dynamic SAddr not present in allocMap */
	return SAddr(p);
}

void *NativeExecutionEngine::saddrToPtr(SAddr addr) const
{
	if (addr.isNull())
		return nullptr;
	uintptr_t off = addr.getAddress();
	if (addr.isStatic())
		return reinterpret_cast<void *>(off);
	if (addr.isAutomatic()) {
		ERROR_ON(off >= autoSize, "NativeExecutionEngine: automatic arena exhausted!\n");
		return reinterpret_cast<void *>(autoBase + off);
	}
	ERROR_ON(off >= heapSize, "NativeExecutionEngine: heap arena exhausted!\n");
	return reinterpret_cast<void *>(heapBase + off);
}

bool NativeExecutionEngine::isStaticallyAllocated(SAddr addr) const
{
	if (!addr.isStatic())
		return false;
	return findStaticGlobal(addr.getAddress()) != nullptr;
}

SVal NativeExecutionEngine::getLocInitVal(const AAccess &access)
{
	uintptr_t p = access.getAddr().getAddress();
	size_t sz = access.getSize().get();
	const auto *g = findStaticGlobal(p);
	if (!g)
		return SVal(0);
	size_t off = p - g->start;
	uint64_t val = 0;
	size_t copyLen = std::min(sz, std::min<size_t>(sizeof(val), g->initBytes.size() - off));
	std::memcpy(&val, g->initBytes.data() + off, copyLen);
	return SVal(val);
}

std::string NativeExecutionEngine::getStaticName(SAddr addr) const
{
	const auto *g = findStaticGlobal(addr.getAddress());
	if (!g || g->name.empty())
		return {};
	return llvm::demangle(g->name);
}

/* ============================================================================
 * Fiber & Execution Lifecycle
 * ============================================================================ */

void NativeExecutionEngine::initFiberContext(NativeThread &thr)
{
	uintptr_t top = reinterpret_cast<uintptr_t>(thr.stackBase) + thr.stackSize;
	/* Align stack top to 16 bytes; reserve 16 bytes so `ret` lands at 16k + 8 */
	top &= ~uintptr_t(15);
	auto *sp = reinterpret_cast<uintptr_t *>(top - 16);
	sp[0] = reinterpret_cast<uintptr_t>(&genmc_fiber_trampoline);
	sp[1] = 0;

	thr.ctx = FiberContext{};
	thr.ctx.rsp = sp;
	thr.ctx.mxcsr = 0x1f80;
	thr.ctx.fcw = 0x037f;
}

void NativeExecutionEngine::resetThreadTls(int tid)
{
	if (tlsStride == 0 || tid < 0 || static_cast<size_t>(tid) >= MAX_THREADS)
		return;
	auto *dst = reinterpret_cast<uint8_t *>(tlsArenaBase + static_cast<size_t>(tid) * tlsStride);
	std::memcpy(dst, tlsInitTemplate.data(), tlsInitTemplate.size());
}

void NativeExecutionEngine::resetThread(unsigned int id)
{
	auto &thr = threads[id];
	thr.alive = false;
	thr.blocked = false;
	thr.atLoad = false;
	thr.globalInstructions = 0;
	thr.noopThreadDepth = 0;
	thr.allocaStack.clear();
	thr.rng.seed(NativeThread::seed);
	resetThreadTls(static_cast<int>(id));
}

void NativeExecutionEngine::prepareThreadForExecution(unsigned int id)
{
	auto &thr = threads[id];
	initFiberContext(thr);
	thr.alive = true;
	thr.blocked = false;
	thr.atLoad = false;
}

void NativeExecutionEngine::reset()
{
	/* Restore only mutable static globals dirtied during the last execution */
	for (size_t idx : dirtyStaticIndices) {
		auto &g = staticGlobals[idx];
		std::memcpy(reinterpret_cast<void *>(g.start), g.initBytes.data(),
			    g.initBytes.size());
		g.dirty = false;
	}
	dirtyStaticIndices.clear();
	activeHeapSizes.clear();

	curTid = 0;
	scheduledTid = 0;
	for (unsigned int i = 0; i < threads.size(); ++i)
		resetThread(i);
}

void NativeExecutionEngine::setExecutionContext(const std::vector<ThreadInfo> &tis)
{
	threads.resize(1); /* Keep Thread 0 */
	for (const auto &ti : tis)
		addThreadFromInfo(ti);
}

void NativeExecutionEngine::scheduleThread(int tid)
{
	scheduledTid = tid;
}

void NativeExecutionEngine::addThreadFromInfo(const ThreadInfo &ti)
{
	ERROR_ON(static_cast<size_t>(ti.id) >= MAX_THREADS,
		 "NativeExecutionEngine: exceeded MAX_THREADS!\n");

	void *fn = idToFuncPtr.at(ti.funId);
	void *arg = reinterpret_cast<void *>(ti.arg.get());
	auto nameIt = funcPtrToName.find(fn);
	std::string fname = (nameIt != funcPtrToName.end()) ? nameIt->second : "thread_fn";

	if (static_cast<size_t>(ti.id) == threads.size()) {
		NativeThread thr;
		thr.id = ti.id;
		thr.parentId = ti.parentId;
		thr.startFn = fn;
		thr.arg = arg;
		thr.funName = std::move(fname);
		thr.stackBase = reinterpret_cast<void *>(stackArenaBase +
							 static_cast<size_t>(ti.id) *
								 FIBER_STACK_SIZE);
		thr.stackSize = FIBER_STACK_SIZE;
		resetThreadTls(ti.id);
		initFiberContext(thr);
		thr.alive = true;
		threads.push_back(std::move(thr));
	} else {
		auto &thr = threads[ti.id];
		thr.parentId = ti.parentId;
		thr.startFn = fn;
		thr.arg = arg;
		thr.funName = std::move(fname);
		thr.globalInstructions = 0;
		thr.allocaStack.clear();
		thr.blocked = false;
		thr.atLoad = false;
		thr.rng.seed(NativeThread::seed);
		resetThreadTls(ti.id);
		initFiberContext(thr);
		thr.alive = true;
	}
}

void NativeExecutionEngine::addRecoveryThread(int /*tid*/) {}
void NativeExecutionEngine::setupRecoveryRoutine(int /*tid*/) {}
void NativeExecutionEngine::cleanupRecoveryRoutine(int /*tid*/) {}
void NativeExecutionEngine::runRecovery() {}

bool NativeExecutionEngine::isThreadAlive(int tid) const
{
	return tid >= 0 && static_cast<size_t>(tid) < threads.size() && threads[tid].alive;
}

bool NativeExecutionEngine::isCurThreadBlocked() const
{
	return threads[curTid].blocked;
}

unsigned int NativeExecutionEngine::getThreadGlobalInsts(int tid) const
{
	return threads[tid].globalInstructions;
}

bool NativeExecutionEngine::isNextThreadInstLoad(int tid) const
{
	return threads[tid].atLoad;
}

std::string NativeExecutionEngine::getThreadLabel(int tid) const
{
	const auto &thr = threads[tid];
	return "<" + std::to_string(thr.parentId) + ", " + std::to_string(thr.id) + "> " +
	       thr.funName;
}

std::string NativeExecutionEngine::getThreadFunName(int tid) const
{
	return threads[tid].funName;
}

std::pair<int, std::string> NativeExecutionEngine::getThreadPrefixLOC(int tid,
								      unsigned int idx) const
{
	if (tid < 0 || static_cast<size_t>(tid) >= threads.size())
		return {0, ""};
	const auto &evLocs = threads[tid].eventLocIds;
	if (idx >= evLocs.size())
		return {0, ""};
	uint32_t locId = evLocs[idx];
	if (locId >= compiled->meta.locTable.size())
		return {0, ""};
	return compiled->meta.locTable[locId];
}

void NativeExecutionEngine::printCurCallStack(raw_ostream &os) const
{
	os << " [native tid=" << curTid << " fn=" << llvm::demangle(threads[curTid].funName) << "]";
}

std::unique_ptr<SavedEEState> NativeExecutionEngine::saveEEState()
{
	return std::make_unique<SavedEEState>();
}

void NativeExecutionEngine::restoreEEState(std::unique_ptr<SavedEEState> /*s*/) {}

void NativeExecutionEngine::replayExecutionBefore(const VectorClock & /*before*/)
{
	/* Debug locations are recorded live per event in threads[tid].eventLocIds,
	 * so no re-execution is needed to format error traces. */
}

int NativeExecutionEngine::runAsMain(const std::string & /*mainFunName*/)
{
	auto *prevEngine = gActiveEngine;
	gActiveEngine = this;

	programState = ProgramState::Main;
	prepareThreadForExecution(0);
	driver->handleExecutionStart();

	if (driver->scheduleNext()) {
		curTid = scheduledTid;
		genmc_fiber_switch(&driverCtx, &threads[curTid].ctx);
	}

	driver->handleExecutionEnd();
	gActiveEngine = prevEngine;
	return 0;
}

void NativeExecutionEngine::fiberEntry()
{
	int tid = curTid;
	if (tid == 0) {
		entryWrapperFn();
		finishCurrentThread(SVal(0));
	} else {
		using StartRoutine = void *(*)(void *);
		auto fn = reinterpret_cast<StartRoutine>(threads[tid].startFn);
		void *ret = fn(threads[tid].arg);
		finishCurrentThread(SVal(reinterpret_cast<uintptr_t>(ret)));
	}
}

void NativeExecutionEngine::finishCurrentThread(SVal retVal)
{
	/* Free any remaining frame allocas */
	rtFrameExit(0);
	incPos(0);
	driver->handleThreadFinish(ThreadFinishLabel::create(currPos(), retVal));
	threads[curTid].alive = false;
	threads[curTid].atLoad = false;
	maybeYield(false);
	/* Execution ended or switched away permanently */
	genmc_fiber_switch(&threads[curTid].ctx, &driverCtx);
}

void NativeExecutionEngine::maybeYield(bool beforeLoad)
{
	threads[curTid].atLoad = beforeLoad;
	bool cont = driver->scheduleNext();
	if (!cont) {
		int prev = curTid;
		genmc_fiber_switch(&threads[prev].ctx, &driverCtx);
		return;
	}
	if (scheduledTid != curTid) {
		int prev = curTid;
		curTid = scheduledTid;
		genmc_fiber_switch(&threads[prev].ctx, &threads[curTid].ctx);
	}
}

Event NativeExecutionEngine::incPos(uint32_t locId)
{
	auto &thr = threads[curTid];
	unsigned int idx = ++thr.globalInstructions;
	if (thr.eventLocIds.size() <= idx)
		thr.eventLocIds.resize(idx + 1, 0);
	thr.eventLocIds[idx] = locId;
	return Event(curTid, idx);
}

void NativeExecutionEngine::decPos()
{
	--threads[curTid].globalInstructions;
}

/* ============================================================================
 * Memory Access Runtime Handlers
 * ============================================================================ */

static void mirrorWriteIfValid(void *ptr, uint64_t val, uint32_t size, uintptr_t heapBase,
			       size_t heapSize, uintptr_t autoBase, size_t autoSize,
			       bool isMutableStatic)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
	if ((p >= heapBase && p + size <= heapBase + heapSize) ||
	    (p >= autoBase && p + size <= autoBase + autoSize) || isMutableStatic) {
		std::memcpy(ptr, &val, size);
	}
}

uint64_t NativeExecutionEngine::loadChunk(void *ptr, uint32_t size, AtomicOrdering ord, AType atype,
					  uint32_t locId, bool allowUninit)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);

	/* Fast path: TLS or native fiber stack */
	if (isTlsPtr(p) || isFiberStackPtr(p)) {
		uint64_t v = 0;
		std::memcpy(&v, ptr, size);
		return v;
	}

	/* Fast path: non-atomic read of immutable constant global (.rodata) */
	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(ptr, &isStatic, &staticIdx);
	if (isStatic && ord == AtomicOrdering::NotAtomic && staticGlobals[staticIdx].isConst &&
	    p + size <= staticGlobals[staticIdx].end) {
		uint64_t v = 0;
		std::memcpy(&v, ptr, size);
		return v;
	}

	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(locId);
		auto rLab = ReadLabel::create(currPos(), ord, saddr, ASize(size), atype);
		if (allowUninit)
			rLab->setAllowUninit(true);
		auto ret = driver->handleLoad(std::move(rLab));
		if (ret.has_value()) {
			if (driver->isMoot() || driver->isHalting() || threads[curTid].blocked)
				maybeYield(false);
			return ret->get();
		}
		decPos();
		maybeYield(false);
	}
}

void NativeExecutionEngine::storeChunk(void *ptr, uint64_t val, uint32_t size, AtomicOrdering ord,
				       AType atype, uint32_t locId)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);

	/* Fast path: TLS or native fiber stack */
	if (isTlsPtr(p) || isFiberStackPtr(p)) {
		std::memcpy(ptr, &val, size);
		return;
	}

	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(ptr, &isStatic, &staticIdx);
	bool isMutableStatic = isStatic && !staticGlobals[staticIdx].isConst &&
			       p + size <= staticGlobals[staticIdx].end;

	incPos(locId);
	driver->handleStore(WriteLabel::create(currPos(), ord, saddr, ASize(size), atype, SVal(val)));

	if (!driver->isHalting() && !driver->isMoot()) {
		if (isMutableStatic)
			markStaticDirty(staticIdx);
		mirrorWriteIfValid(ptr, val, size, heapBase, heapSize, autoBase, autoSize,
				   isMutableStatic);
	}

	maybeYield(false);
}

uint64_t NativeExecutionEngine::rtLoad(void *ptr, uint32_t size, int ordInt, int atypeInt,
				       uint32_t locId, bool allowUninit)
{
	auto ord = static_cast<AtomicOrdering>(ordInt);
	auto atype = static_cast<AType>(atypeInt);
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);

	/* Fast path for TLS, fiber stack, or immutable constant global */
	if (isTlsPtr(p) || isFiberStackPtr(p)) {
		uint64_t v = 0;
		std::memcpy(&v, ptr, size);
		return v;
	}

	bool isPow2 = (size == 1 || size == 2 || size == 4 || size == 8);
	bool crossesWord = ((p & 7) + size > 8);
	if (ord == AtomicOrdering::NotAtomic && (!isPow2 || crossesWord)) {
		uint64_t res = 0;
		rtLoadBytes(ptr, &res, size, ordInt, locId, allowUninit);
		return res;
	}

	return loadChunk(ptr, size, ord, atype, locId, allowUninit);
}

void NativeExecutionEngine::rtLoadBytes(void *ptr, void *outBuf, uint64_t size, int ordInt,
					uint32_t locId, bool allowUninit)
{
	auto ord = static_cast<AtomicOrdering>(ordInt);
	uintptr_t baseAddr = reinterpret_cast<uintptr_t>(ptr);

	if (isTlsPtr(baseAddr) || isFiberStackPtr(baseAddr)) {
		std::memcpy(outBuf, ptr, size);
		return;
	}

	auto *dst = static_cast<uint8_t *>(outBuf);
	uint64_t off = 0;
	while (off < size) {
		uintptr_t cur = baseAddr + off;
		uint64_t room = 8 - (cur & 7);
		uint64_t rem = size - off;
		uint32_t chunk = static_cast<uint32_t>(std::min(room, rem));
		if (chunk >= 8 && (cur & 7) == 0)
			chunk = 8;
		else if (chunk >= 4 && (cur & 3) == 0)
			chunk = 4;
		else if (chunk >= 2 && (cur & 1) == 0)
			chunk = 2;
		else
			chunk = 1;
		uint64_t v = loadChunk(reinterpret_cast<void *>(cur), chunk, ord, AType::Unsigned,
				       locId, allowUninit);
		std::memcpy(dst + off, &v, chunk);
		off += chunk;
	}
}

void NativeExecutionEngine::rtStore(void *ptr, uint64_t val, uint32_t size, int ordInt,
				    int atypeInt, uint32_t locId)
{
	auto ord = static_cast<AtomicOrdering>(ordInt);
	auto atype = static_cast<AType>(atypeInt);
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);

	if (isTlsPtr(p) || isFiberStackPtr(p)) {
		std::memcpy(ptr, &val, size);
		return;
	}

	bool isPow2 = (size == 1 || size == 2 || size == 4 || size == 8);
	bool crossesWord = ((p & 7) + size > 8);
	if (ord == AtomicOrdering::NotAtomic && (!isPow2 || crossesWord)) {
		rtStoreBytes(ptr, &val, size, ordInt, locId);
		return;
	}

	storeChunk(ptr, val, size, ord, atype, locId);
}

void NativeExecutionEngine::rtStoreBytes(void *ptr, const void *inBuf, uint64_t size, int ordInt,
					 uint32_t locId)
{
	auto ord = static_cast<AtomicOrdering>(ordInt);
	uintptr_t baseAddr = reinterpret_cast<uintptr_t>(ptr);

	if (isTlsPtr(baseAddr) || isFiberStackPtr(baseAddr)) {
		std::memcpy(ptr, inBuf, size);
		return;
	}

	const auto *src = static_cast<const uint8_t *>(inBuf);
	uint64_t off = 0;
	while (off < size) {
		uintptr_t cur = baseAddr + off;
		uint64_t room = 8 - (cur & 7);
		uint64_t rem = size - off;
		uint32_t chunk = static_cast<uint32_t>(std::min(room, rem));
		if (chunk >= 8 && (cur & 7) == 0)
			chunk = 8;
		else if (chunk >= 4 && (cur & 3) == 0)
			chunk = 4;
		else if (chunk >= 2 && (cur & 1) == 0)
			chunk = 2;
		else
			chunk = 1;
		uint64_t v = 0;
		std::memcpy(&v, src + off, chunk);
		storeChunk(reinterpret_cast<void *>(cur), v, chunk, ord, AType::Unsigned, locId);
		off += chunk;
	}
}

static uint64_t maskToSize(uint64_t v, uint32_t size)
{
	if (size >= 8)
		return v;
	return v & ((1ULL << (size * 8)) - 1);
}

uint64_t NativeExecutionEngine::rtCmpXchg(void *ptr, uint64_t cmpVal, uint64_t newVal,
					  uint32_t size, int succOrdInt, int /*failOrdInt*/,
					  int atypeInt, uint8_t *okOut, uint32_t locId)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
	cmpVal = maskToSize(cmpVal, size);
	newVal = maskToSize(newVal, size);

	if (isTlsPtr(p) || isFiberStackPtr(p)) {
		uint64_t old = 0;
		std::memcpy(&old, ptr, size);
		old = maskToSize(old, size);
		bool ok = (old == cmpVal);
		if (ok)
			std::memcpy(ptr, &newVal, size);
		*okOut = ok ? 1 : 0;
		return old;
	}

	auto ord = static_cast<AtomicOrdering>(succOrdInt);
	auto atype = static_cast<AType>(atypeInt);
	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(ptr, &isStatic, &staticIdx);
	bool isMutableStatic = isStatic && !staticGlobals[staticIdx].isConst &&
			       p + size <= staticGlobals[staticIdx].end;

	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(locId);
		auto ret = driver->handleLoad(CasReadLabel::create(
			currPos(), ord, saddr, ASize(size), atype, SVal(cmpVal), SVal(newVal)));
		if (!ret.has_value()) {
			decPos();
			maybeYield(false);
			continue;
		}
		uint64_t old = maskToSize(ret->get(), size);
		bool ok = (old == cmpVal);
		if (ok && !driver->isHalting() && !driver->isMoot()) {
			incPos(locId);
			driver->handleStore(CasWriteLabel::create(currPos(), ord, saddr,
								  ASize(size), atype, SVal(newVal)));
			if (!driver->isHalting() && !driver->isMoot()) {
				if (isMutableStatic)
					markStaticDirty(staticIdx);
				mirrorWriteIfValid(ptr, newVal, size, heapBase, heapSize, autoBase,
						   autoSize, isMutableStatic);
			}
		}
		*okOut = ok ? 1 : 0;
		maybeYield(false);
		return old;
	}
}

uint64_t NativeExecutionEngine::rtAtomicRMW(void *ptr, uint64_t val, uint32_t size, int opInt,
					    int ordInt, int atypeInt, uint32_t locId,
					    uint32_t wattrInt)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
	auto op = static_cast<AtomicRMWInst::BinOp>(opInt);
	auto wattr = static_cast<WriteAttr>(wattrInt);
	val = maskToSize(val, size);

	if (isTlsPtr(p) || isFiberStackPtr(p)) {
		uint64_t old = 0;
		std::memcpy(&old, ptr, size);
		old = maskToSize(old, size);
		uint64_t updated = maskToSize(
			computeAtomicRMWOperation(SVal(old), SVal(val), ASize(size), op).get(),
			size);
		std::memcpy(ptr, &updated, size);
		return old;
	}

	auto ord = static_cast<AtomicOrdering>(ordInt);
	auto atype = static_cast<AType>(atypeInt);
	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(ptr, &isStatic, &staticIdx);
	bool isMutableStatic = isStatic && !staticGlobals[staticIdx].isConst &&
			       p + size <= staticGlobals[staticIdx].end;

	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(locId);
		auto ret = driver->handleLoad(FaiReadLabel::create(
			currPos(), ord, saddr, ASize(size), atype, op, SVal(val), wattr));
		if (!ret.has_value()) {
			decPos();
			maybeYield(false);
			continue;
		}
		uint64_t old = maskToSize(ret->get(), size);
		uint64_t updated = maskToSize(
			computeAtomicRMWOperation(SVal(old), SVal(val), ASize(size), op).get(),
			size);
		if (!threads[curTid].blocked && !driver->isHalting() && !driver->isMoot()) {
			incPos(locId);
			driver->handleStore(FaiWriteLabel::create(currPos(), ord, saddr,
								  ASize(size), atype,
								  SVal(updated), wattr));
			if (!driver->isHalting() && !driver->isMoot()) {
				if (isMutableStatic)
					markStaticDirty(staticIdx);
				mirrorWriteIfValid(ptr, updated, size, heapBase, heapSize, autoBase,
						   autoSize, isMutableStatic);
			}
		}
		maybeYield(false);
		return old;
	}
}

void NativeExecutionEngine::rtNoopThreadEnter()
{
	++threads[curTid].noopThreadDepth;
}

void NativeExecutionEngine::rtNoopThreadExit()
{
	if (threads[curTid].noopThreadDepth > 0)
		--threads[curTid].noopThreadDepth;
}

void NativeExecutionEngine::rtFence(int ordInt, uint32_t locId)
{
	incPos(locId);
	driver->handleFence(FenceLabel::create(currPos(), static_cast<AtomicOrdering>(ordInt)));
	maybeYield(false);
}

void *NativeExecutionEngine::rtMemcpy(void *dst, const void *src, uint64_t len, uint32_t locId)
{
	if (len == 0)
		return dst;
	uintptr_t d = reinterpret_cast<uintptr_t>(dst);
	uintptr_t s = reinterpret_cast<uintptr_t>(src);

	bool dstLocal = isTlsPtr(d) || isFiberStackPtr(d);
	bool srcLocal = isTlsPtr(s) || isFiberStackPtr(s);
	if (dstLocal && srcLocal) {
		std::memcpy(dst, src, len);
		return dst;
	}

	auto *dBytes = static_cast<uint8_t *>(dst);
	auto *sBytes = const_cast<uint8_t *>(static_cast<const uint8_t *>(src));

	uint64_t i = 0;
	if (((d ^ s) & 7) == 0) {
		while (i < len && (((d + i) & 7) != 0)) {
			uint64_t v = loadChunk(sBytes + i, 1, AtomicOrdering::NotAtomic,
					       AType::Unsigned, locId, true);
			storeChunk(dBytes + i, v, 1, AtomicOrdering::NotAtomic, AType::Unsigned,
				   locId);
			++i;
		}
		while (i + 8 <= len) {
			uint64_t v = loadChunk(sBytes + i, 8, AtomicOrdering::NotAtomic,
					       AType::Unsigned, locId, true);
			storeChunk(dBytes + i, v, 8, AtomicOrdering::NotAtomic, AType::Unsigned,
				   locId);
			i += 8;
		}
	}
	for (; i < len; ++i) {
		uint64_t v = loadChunk(sBytes + i, 1, AtomicOrdering::NotAtomic, AType::Unsigned,
				       locId, true);
		storeChunk(dBytes + i, v, 1, AtomicOrdering::NotAtomic, AType::Unsigned, locId);
	}
	return dst;
}

void *NativeExecutionEngine::rtMemmove(void *dst, const void *src, uint64_t len, uint32_t locId)
{
	if (len == 0 || dst == src)
		return dst;
	uintptr_t d = reinterpret_cast<uintptr_t>(dst);
	uintptr_t s = reinterpret_cast<uintptr_t>(src);
	if ((isTlsPtr(d) || isFiberStackPtr(d)) && (isTlsPtr(s) || isFiberStackPtr(s))) {
		std::memmove(dst, src, len);
		return dst;
	}

	std::vector<uint8_t> tmp(len);
	auto *sBytes = const_cast<uint8_t *>(static_cast<const uint8_t *>(src));
	auto *dBytes = static_cast<uint8_t *>(dst);
	for (uint64_t i = 0; i < len; ++i) {
		tmp[i] = static_cast<uint8_t>(loadChunk(sBytes + i, 1, AtomicOrdering::NotAtomic,
							AType::Unsigned, locId, true));
	}
	for (uint64_t i = 0; i < len; ++i) {
		storeChunk(dBytes + i, tmp[i], 1, AtomicOrdering::NotAtomic, AType::Unsigned,
			   locId);
	}
	return dst;
}

void *NativeExecutionEngine::rtMemset(void *dst, uint8_t val, uint64_t len, uint32_t locId)
{
	if (len == 0)
		return dst;
	uintptr_t d = reinterpret_cast<uintptr_t>(dst);
	if (isTlsPtr(d) || isFiberStackPtr(d)) {
		std::memset(dst, val, len);
		return dst;
	}

	auto *dBytes = static_cast<uint8_t *>(dst);
	uint64_t wordVal = static_cast<uint64_t>(val) * 0x0101010101010101ULL;
	uint64_t i = 0;
	while (i < len && (((d + i) & 7) != 0)) {
		storeChunk(dBytes + i, val, 1, AtomicOrdering::NotAtomic, AType::Unsigned, locId);
		++i;
	}
	while (i + 8 <= len) {
		storeChunk(dBytes + i, wordVal, 8, AtomicOrdering::NotAtomic, AType::Unsigned,
			   locId);
		i += 8;
	}
	for (; i < len; ++i) {
		storeChunk(dBytes + i, val, 1, AtomicOrdering::NotAtomic, AType::Unsigned, locId);
	}
	return dst;
}

/* ============================================================================
 * Frame Alloca, TLS, Panic & Abort Handlers
 * ============================================================================ */

uint64_t NativeExecutionEngine::rtFrameEnter()
{
	return threads[curTid].allocaStack.size();
}

void NativeExecutionEngine::rtFrameExit(uint64_t mark)
{
	auto &stk = threads[curTid].allocaStack;
	while (stk.size() > mark) {
		SAddr addr = stk.back();
		stk.pop_back();
		incPos(0);
		driver->handleFree(FreeLabel::create(currPos(), addr));
		maybeYield(false);
	}
}

void *NativeExecutionEngine::rtAlloca(uint64_t size, uint64_t align, uint32_t locId)
{
	if (size == 0)
		size = 1;
	if (align < 8 || (align & (align - 1)) != 0)
		align = 8;

	incPos(locId);
	SVal saddrVal = driver->handleMalloc(MallocLabel::create(
		currPos(), static_cast<unsigned int>(size), static_cast<unsigned int>(align),
		StorageDuration::SD_Automatic, StorageType::ST_Volatile, AddressSpace::AS_User,
		EventDeps()));
	SAddr saddr(saddrVal.get());
	threads[curTid].allocaStack.push_back(saddr);
	void *nativePtr = saddrToPtr(saddr);
	maybeYield(false);
	return nativePtr;
}

void *NativeExecutionEngine::rtTlsAddr(uint64_t offset)
{
	return reinterpret_cast<void *>(tlsArenaBase + static_cast<size_t>(curTid) * tlsStride +
					offset);
}

void NativeExecutionEngine::rtRustPanic()
{
	driver->reportError({currPos(), VerificationError::VE_Safety,
			     "Thread panicked (rust_begin_unwind called)"});
	maybeYield(false);
	genmc_fiber_switch(&threads[curTid].ctx, &driverCtx);
}

void NativeExecutionEngine::rtAbort()
{
	driver->reportError({currPos(), VerificationError::VE_Safety, "Program called abort()"});
	maybeYield(false);
	genmc_fiber_switch(&threads[curTid].ctx, &driverCtx);
}

/* ============================================================================
 * __VERIFIER_* & Allocator / Thread / Sync Runtime Handlers
 * ============================================================================ */

void *NativeExecutionEngine::rtMalloc(uint64_t size, uint64_t align, bool zeroed)
{
	if (size == 0) {
		driver->reportError(
			{currPos(), VerificationError::VE_Allocation, "Invalid size in malloc()"});
		maybeYield(false);
		return nullptr;
	}
	if (align == 0 || (align & (align - 1)) != 0) {
		driver->reportError({currPos(), VerificationError::VE_Allocation,
				     "Invalid alignment in aligned_alloc()"});
		maybeYield(false);
		return nullptr;
	}
	align = std::max<uint64_t>(align, alignof(std::max_align_t));

	incPos(0);
	SVal saddrVal = driver->handleMalloc(MallocLabel::create(
		currPos(), static_cast<unsigned int>(size), static_cast<unsigned int>(align),
		StorageDuration::SD_Heap, StorageType::ST_Volatile, AddressSpace::AS_User,
		EventDeps()));
	SAddr saddr(saddrVal.get());
	void *nativePtr = saddrToPtr(saddr);
	if (nativePtr)
		activeHeapSizes[reinterpret_cast<uintptr_t>(nativePtr)] = size;
	maybeYield(false);

	if (zeroed && nativePtr) {
		rtMemset(nativePtr, 0, size, 0);
	}
	return nativePtr;
}

void *NativeExecutionEngine::rtRealloc(void *ptr, uint64_t newSize)
{
	if (!ptr)
		return rtMalloc(newSize ? newSize : 1, alignof(std::max_align_t), false);
	if (newSize == 0) {
		rtFree(ptr);
		return nullptr;
	}
	uint64_t oldSize = 0;
	auto it = activeHeapSizes.find(reinterpret_cast<uintptr_t>(ptr));
	if (it != activeHeapSizes.end())
		oldSize = it->second;

	void *newPtr = rtMalloc(newSize, alignof(std::max_align_t), false);
	if (!newPtr)
		return nullptr;
	uint64_t copyLen = std::min(oldSize, newSize);
	if (copyLen > 0)
		rtMemcpy(newPtr, ptr, copyLen, 0);
	rtFree(ptr);
	return newPtr;
}

void *NativeExecutionEngine::rtRustRealloc(void *ptr, uint64_t oldSize, uint64_t align,
					   uint64_t newSize)
{
	if (!ptr)
		return rtMalloc(newSize ? newSize : 1, align ? align : alignof(std::max_align_t),
				false);
	if (newSize == 0) {
		rtFree(ptr);
		return nullptr;
	}
	void *newPtr = rtMalloc(newSize, align ? align : alignof(std::max_align_t), false);
	if (!newPtr)
		return nullptr;
	uint64_t copyLen = std::min(oldSize, newSize);
	if (copyLen > 0)
		rtMemcpy(newPtr, ptr, copyLen, 0);
	rtFree(ptr);
	return newPtr;
}

void NativeExecutionEngine::rtFree(void *ptr)
{
	if (!ptr)
		return;
	activeHeapSizes.erase(reinterpret_cast<uintptr_t>(ptr));
	SAddr saddr = ptrToSAddr(ptr);
	incPos(0);
	driver->handleFree(FreeLabel::create(currPos(), saddr));
	maybeYield(false);
}

static constexpr int32_t NATIVE_NOOP_THREAD_TID = 0x7FFF0000;

int32_t NativeExecutionEngine::rtThreadCreate(void * /*attr*/, void *startFn, void *arg,
					      int32_t symm)
{
	if (threads[curTid].noopThreadDepth > 0)
		return NATIVE_NOOP_THREAD_TID;

	if (!startFn) {
		driver->reportError({currPos(), VerificationError::VE_InvalidCreate,
				     "Invalid argument in pthread_create(): NULL pointer"});
		maybeYield(false);
		return -1;
	}

	unsigned int funId = 0;
	auto it = funcPtrToId.find(startFn);
	if (it != funcPtrToId.end()) {
		funId = it->second;
	} else {
		funId = static_cast<unsigned int>(idToFuncPtr.size());
		idToFuncPtr.push_back(startFn);
		funcPtrToId.emplace(startFn, funId);
	}

	incPos(0);
	ThreadInfo info(-1, curTid, funId, SVal(reinterpret_cast<uintptr_t>(arg)), symm);
	int tid = driver->handleThreadCreate(ThreadCreateLabel::create(currPos(), info));
	maybeYield(false);
	return tid;
}

void *NativeExecutionEngine::rtThreadJoin(int64_t tidRaw)
{
	int32_t tid = static_cast<int32_t>(static_cast<uint32_t>(tidRaw));
	if (tid == NATIVE_NOOP_THREAD_TID)
		return nullptr;

	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(0);
		auto ret = driver->handleThreadJoin(ThreadJoinLabel::create(currPos(), tid));
		if (ret.has_value()) {
			maybeYield(false);
			return reinterpret_cast<void *>(ret->get());
		}
		decPos();
		maybeYield(false);
	}
}

void NativeExecutionEngine::rtThreadExit(void *retval)
{
	finishCurrentThread(SVal(reinterpret_cast<uintptr_t>(retval)));
}

int32_t NativeExecutionEngine::rtThreadSelf()
{
	return curTid;
}

int32_t NativeExecutionEngine::rtAtExit(void * /*fn*/)
{
	return 0;
}

int32_t NativeExecutionEngine::rtMutexInit(void *lock, void * /*attr*/)
{
	storeChunk(lock, 0, 4, AtomicOrdering::NotAtomic, AType::Signed, 0);
	return 0;
}

int32_t NativeExecutionEngine::rtMutexLock(void *lock, uint32_t byteSize)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(lock);
	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(lock, &isStatic, &staticIdx);
	bool isMutableStatic = isStatic && !staticGlobals[staticIdx].isConst &&
			       p + byteSize <= staticGlobals[staticIdx].end;

	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(0);
		auto annot = ReadLabel::AnnotVP(
			NeExpr<AnnotID>::create(
				RegisterExpr<AnnotID>::create(ASize(byteSize).getBits(), 0),
				ConcreteExpr<AnnotID>::create(ASize(byteSize).getBits(), 1))
				.release());
		auto ret = driver->handleLoad(LockCasReadLabel::create(
			currPos(), saddr, ASize(byteSize), std::move(annot)));
		if (!ret.has_value()) {
			decPos();
			maybeYield(false);
			continue;
		}
		if (!threads[curTid].blocked && !driver->isHalting() && !driver->isMoot()) {
			if (*ret == SVal(0)) {
				incPos(0);
				driver->handleStore(LockCasWriteLabel::create(currPos(), saddr,
									      ASize(byteSize)));
				if (!driver->isHalting() && !driver->isMoot()) {
					if (isMutableStatic)
						markStaticDirty(staticIdx);
					mirrorWriteIfValid(lock, 1, byteSize, heapBase, heapSize,
							   autoBase, autoSize, isMutableStatic);
				}
			} else {
				incPos(0);
				driver->handleBlock(LockNotAcqBlockLabel::create(currPos()));
			}
		}
		maybeYield(false);
		return 0;
	}
}

int32_t NativeExecutionEngine::rtMutexUnlock(void *lock, uint32_t byteSize)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(lock);
	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(lock, &isStatic, &staticIdx);
	bool isMutableStatic = isStatic && !staticGlobals[staticIdx].isConst &&
			       p + byteSize <= staticGlobals[staticIdx].end;

	incPos(0);
	driver->handleStore(UnlockWriteLabel::create(currPos(), saddr, ASize(byteSize)));
	if (!driver->isHalting() && !driver->isMoot()) {
		if (isMutableStatic)
			markStaticDirty(staticIdx);
		mirrorWriteIfValid(lock, 0, byteSize, heapBase, heapSize, autoBase, autoSize,
				   isMutableStatic);
	}
	maybeYield(false);
	return 0;
}

int32_t NativeExecutionEngine::rtMutexTrylock(void *lock, uint32_t byteSize)
{
	uintptr_t p = reinterpret_cast<uintptr_t>(lock);
	bool isStatic = false;
	size_t staticIdx = 0;
	SAddr saddr = ptrToSAddr(lock, &isStatic, &staticIdx);
	bool isMutableStatic = isStatic && !staticGlobals[staticIdx].isConst &&
			       p + byteSize <= staticGlobals[staticIdx].end;

	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(0);
		auto annot = ReadLabel::AnnotVP(
			NeExpr<AnnotID>::create(
				RegisterExpr<AnnotID>::create(ASize(byteSize).getBits(), 0),
				ConcreteExpr<AnnotID>::create(ASize(byteSize).getBits(), 1))
				.release());
		auto ret = driver->handleLoad(TrylockCasReadLabel::create(
			currPos(), saddr, ASize(byteSize), std::move(annot)));
		if (!ret.has_value()) {
			decPos();
			maybeYield(false);
			continue;
		}
		bool acquired = (*ret == SVal(0));
		if (acquired && !driver->isHalting() && !driver->isMoot()) {
			incPos(0);
			driver->handleStore(
				TrylockCasWriteLabel::create(currPos(), saddr, ASize(byteSize)));
			if (!driver->isHalting() && !driver->isMoot()) {
				if (isMutableStatic)
					markStaticDirty(staticIdx);
				mirrorWriteIfValid(lock, 1, byteSize, heapBase, heapSize, autoBase,
						   autoSize, isMutableStatic);
			}
		}
		maybeYield(false);
		return acquired ? 0 : 1;
	}
}

int32_t NativeExecutionEngine::rtMutexDestroy(void * /*lock*/)
{
	return 0;
}

int32_t NativeExecutionEngine::rtBarrierInit(void *barrier, void * /*attr*/, uint32_t count)
{
	if (count == 0) {
		driver->reportError({currPos(), VerificationError::VE_InvalidBInit,
				     "Invalid count in pthread_barrier_init()"});
		maybeYield(false);
		return -1;
	}
	storeChunk(barrier, count, 4, AtomicOrdering::NotAtomic, AType::Unsigned, 0);
	return 0;
}

int32_t NativeExecutionEngine::rtBarrierWait(void *barrier)
{
	SAddr saddr = ptrToSAddr(barrier);
	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(0);
		auto ret = driver->handleLoad(BIncFaiReadLabel::create(
			currPos(), AtomicOrdering::AcquireRelease, saddr, ASize(4),
			AType::Unsigned, AtomicRMWInst::Sub, SVal(1)));
		if (!ret.has_value()) {
			decPos();
			maybeYield(false);
			continue;
		}
		SVal newVal = *ret - SVal(1);
		if (newVal == SVal(0)) {
			incPos(0);
			driver->handleStore(BIncFaiWriteLabel::create(
				currPos(), AtomicOrdering::AcquireRelease, saddr, ASize(4),
				AType::Unsigned, SVal(0)));
		} else {
			incPos(0);
			driver->handleStore(BIncFaiWriteLabel::create(
				currPos(), AtomicOrdering::AcquireRelease, saddr, ASize(4),
				AType::Unsigned, newVal));
		}
		break;
	}
	while (true) {
		maybeYield(true);
		threads[curTid].atLoad = false;
		incPos(0);
		auto wret = driver->handleLoad(BWaitReadLabel::create(
			currPos(), AtomicOrdering::Acquire, saddr, ASize(4), AType::Unsigned));
		if (!wret.has_value()) {
			decPos();
			maybeYield(false);
			continue;
		}
		maybeYield(false);
		return (*wret == SVal(0)) ? 0 : 0;
	}
}

int32_t NativeExecutionEngine::rtBarrierDestroy(void * /*barrier*/)
{
	return 0;
}

void NativeExecutionEngine::rtAssume(int32_t cond)
{
	if (!cond) {
		incPos(0);
		driver->handleBlock(UserBlockLabel::create(currPos()));
		maybeYield(false);
	}
}

void NativeExecutionEngine::rtAssertFail(const char *msg)
{
	std::string err = msg ? (std::string("Assertion violation: ") + msg) : "Assertion failed";
	driver->reportError({currPos(), VerificationError::VE_Safety, err});
	maybeYield(false);
	genmc_fiber_switch(&threads[curTid].ctx, &driverCtx);
}

int32_t NativeExecutionEngine::rtNondetInt()
{
	std::uniform_int_distribution<int32_t> dist(std::numeric_limits<int32_t>::min(),
						    std::numeric_limits<int32_t>::max());
	return dist(threads[curTid].rng);
}

void NativeExecutionEngine::rtSpinStart()
{
	incPos(0);
	driver->handleSpinStart(SpinStartLabel::create(currPos()));
	maybeYield(false);
}

void NativeExecutionEngine::rtSpinEnd(int32_t cond)
{
	if (!cond) {
		incPos(0);
		driver->handleBlock(SpinloopBlockLabel::create(currPos()));
		maybeYield(false);
	}
}

void NativeExecutionEngine::rtLoopBegin()
{
	incPos(0);
	driver->handleLoopBegin(LoopBeginLabel::create(currPos()));
	maybeYield(false);
}

int32_t NativeExecutionEngine::rtOptBegin()
{
	incPos(0);
	bool expand = driver->handleOptional(OptionalLabel::create(currPos()));
	maybeYield(false);
	return expand ? 1 : 0;
}

void NativeExecutionEngine::rtFaiZNESpinEnd()
{
	incPos(0);
	driver->handleFaiZNESpinEnd(FaiZNESpinEndLabel::create(currPos()));
	maybeYield(false);
}

void NativeExecutionEngine::rtLockZNESpinEnd()
{
	incPos(0);
	driver->handleLockZNESpinEnd(LockZNESpinEndLabel::create(currPos()));
	maybeYield(false);
}

void NativeExecutionEngine::rtKillThread(int32_t cond)
{
	if (cond) {
		threads[curTid].alive = false;
		maybeYield(false);
		genmc_fiber_switch(&threads[curTid].ctx, &driverCtx);
	}
}

void *NativeExecutionEngine::rtHazptrAlloc()
{
	incPos(0);
	SVal saddrVal = driver->handleMalloc(MallocLabel::create(
		currPos(), 8U, 8U, StorageDuration::SD_Heap, StorageType::ST_Volatile,
		AddressSpace::AS_Internal, EventDeps()));
	void *p = saddrToPtr(SAddr(saddrVal.get()));
	maybeYield(false);
	return p;
}

void NativeExecutionEngine::rtHazptrProtect(void *hp, void *ptr)
{
	incPos(0);
	driver->handleHpProtect(HpProtectLabel::create(currPos(), ptrToSAddr(hp),
						       ptrToSAddr(ptr)));
	maybeYield(false);
}

void NativeExecutionEngine::rtHazptrClear(void *hp)
{
	incPos(0);
	driver->handleHpProtect(HpProtectLabel::create(currPos(), ptrToSAddr(hp), SAddr()));
	maybeYield(false);
}

void NativeExecutionEngine::rtHazptrFree(void *hp)
{
	rtFree(hp);
}

void NativeExecutionEngine::rtHazptrRetire(void *ptr)
{
	if (!ptr)
		return;
	incPos(0);
	driver->handleFree(HpRetireLabel::create(currPos(), ptrToSAddr(ptr)));
	maybeYield(false);
}
