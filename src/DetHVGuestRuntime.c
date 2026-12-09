/*
 * RustMC / GenMC -- DetHV KVM Guest Runtime Stub.
 *
 * Linked with the NativeInstrumentPass-transformed object file to produce a
 * standard x86_64 Linux ELF binary executed inside DetHV KVM.
 *
 * Design:
 *   - Stack, TLS, and immutable .rodata accesses run purely in Ring-3
 *     (0 VMEXITs).
 *   - Shared heap/static/atomic/thread/alloc operations issue DetHV hypercalls
 *     (syscall 0x44455410..0x44455432) to the host GenMCDriver.
 *   - OS syscalls (getrandom, clock_gettime, nanosleep, VFS, sockets, epoll,
 *     io_uring) and hardware instructions (RDTSC, RDRAND) are handled directly
 *     and deterministically by DetHV's KVM hypervisor.
 */

#define _GNU_SOURCE
#include "DetHVProtocol.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern char **environ;

/* DetHV built-in guest hypercalls */
#define DETHV_HC_SNAPSHOT 0x44455402ULL
#define DETHV_HC_DONE     0x44455403ULL

/* Tables emitted into the instrumented user module by NativeInstrumentPass */
extern const GenMCGlobalDescGuest __genmc_global_table[];
extern const uint64_t __genmc_global_count;
extern const GenMCFuncDescGuest __genmc_func_table[];
extern const uint64_t __genmc_func_count;
extern void (*const __genmc_entry_table[])(void);
extern const uint64_t __genmc_entry_count;
extern const uint64_t __genmc_tls_block_size;

/* ============================================================================
 * Raw x86_64 Syscall / Hypercall Helpers
 * ============================================================================ */

static inline uint64_t genmc_hc6(uint64_t nr, uint64_t a1, uint64_t a2, uint64_t a3,
				 uint64_t a4, uint64_t a5, uint64_t a6)
{
	uint64_t ret;
	register uint64_t r10 __asm__("r10") = a4;
	register uint64_t r8 __asm__("r8") = a5;
	register uint64_t r9 __asm__("r9") = a6;
	__asm__ __volatile__("syscall"
			     : "=a"(ret)
			     : "a"(nr), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
			     : "rcx", "r11", "memory");
	return ret;
}

static inline uint64_t genmc_hc0(uint64_t nr)
{
	return genmc_hc6(nr, 0, 0, 0, 0, 0, 0);
}

static inline uint64_t genmc_hc1(uint64_t nr, uint64_t a1)
{
	return genmc_hc6(nr, a1, 0, 0, 0, 0, 0);
}

static inline uint64_t genmc_hc2(uint64_t nr, uint64_t a1, uint64_t a2)
{
	return genmc_hc6(nr, a1, a2, 0, 0, 0, 0);
}

static inline uint64_t genmc_hc3(uint64_t nr, uint64_t a1, uint64_t a2, uint64_t a3)
{
	return genmc_hc6(nr, a1, a2, a3, 0, 0, 0);
}

static inline uint64_t genmc_hc4(uint64_t nr, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4)
{
	return genmc_hc6(nr, a1, a2, a3, a4, 0, 0);
}

/* ============================================================================
 * Cooperative x86_64 Guest Fibers (System V AMD64 ABI)
 * ============================================================================ */

typedef struct {
	void *rsp;
	uint64_t rbx;
	uint64_t rbp;
	uint64_t r12;
	uint64_t r13;
	uint64_t r14;
	uint64_t r15;
	uint32_t mxcsr;
	uint16_t fcw;
	uint16_t _pad;
} GuestFiberCtx;

typedef struct {
	GuestFiberCtx ctx;
	void *start_fn;
	void *arg;
	uint64_t alloca_depth;
	int saved_errno;
	uint32_t noop_thread_depth;
} GuestFiber;

static __attribute__((naked, noinline)) void
genmc_guest_fiber_switch(GuestFiberCtx *from, GuestFiberCtx *to)
{
	__asm__ __volatile__(
		"movq %%rsp, 0(%%rdi)\n\t"
		"movq %%rbx, 8(%%rdi)\n\t"
		"movq %%rbp, 16(%%rdi)\n\t"
		"movq %%r12, 24(%%rdi)\n\t"
		"movq %%r13, 32(%%rdi)\n\t"
		"movq %%r14, 40(%%rdi)\n\t"
		"movq %%r15, 48(%%rdi)\n\t"
		"stmxcsr 56(%%rdi)\n\t"
		"fnstcw 60(%%rdi)\n\t"
		"movq 0(%%rsi), %%rsp\n\t"
		"movq 8(%%rsi), %%rbx\n\t"
		"movq 16(%%rsi), %%rbp\n\t"
		"movq 24(%%rsi), %%r12\n\t"
		"movq 32(%%rsi), %%r13\n\t"
		"movq 40(%%rsi), %%r14\n\t"
		"movq 48(%%rsi), %%r15\n\t"
		"ldmxcsr 56(%%rsi)\n\t"
		"fldcw 60(%%rsi)\n\t"
		"ret\n\t"
		::: "memory");
}

/* ============================================================================
 * Guest Runtime State (Reset automatically on every dethv_snapshot_restore!)
 * ============================================================================ */

static GenMCGuestMailbox g_mb __attribute__((aligned(64)));
static GuestFiberCtx g_driver_ctx;
static GuestFiber g_fibers[GENMC_DETHV_MAX_THREADS];
static int32_t g_cur_tid = 0;
static int32_t g_active = 0;

static uintptr_t g_heap_base = 0;
static uintptr_t g_heap_end = 0;
static uintptr_t g_auto_base = 0;
static uintptr_t g_auto_end = 0;
static uintptr_t g_stack_base = 0;
static uintptr_t g_stack_end = 0;
static uintptr_t g_main_stack_lo = 0;
static uintptr_t g_main_stack_hi = 0;
static uintptr_t g_tls_base = 0;
static uintptr_t g_tls_end = 0;
static uint64_t g_tls_stride = 64;
static uint8_t *g_tls_template = NULL;
static uintptr_t g_errno_addr = 0;
static uintptr_t g_environ_addr = 0;

typedef struct {
	uintptr_t start;
	uintptr_t end;
} RodataRange;

static RodataRange *g_rodata = NULL;
static size_t g_rodata_count = 0;

static inline int is_local_stack_or_tls(uintptr_t p)
{
	return (p >= g_tls_base && p < g_tls_end) ||
	       (p >= g_stack_base && p < g_stack_end) ||
	       (p >= g_main_stack_lo && p < g_main_stack_hi) ||
	       (g_errno_addr && p >= g_errno_addr && p < g_errno_addr + sizeof(int)) ||
	       (g_environ_addr && p >= g_environ_addr && p < g_environ_addr + sizeof(char **));
}

static int is_const_rodata(uintptr_t p, uint64_t size)
{
	size_t lo = 0, hi = g_rodata_count;
	while (lo < hi) {
		size_t mid = lo + ((hi - lo) >> 1);
		if (g_rodata[mid].start <= p)
			lo = mid + 1;
		else
			hi = mid;
	}
	if (lo == 0)
		return 0;
	const RodataRange *r = &g_rodata[lo - 1];
	return (p >= r->start && p + size <= r->end);
}

static void guest_fiber_trampoline(void);

static void init_guest_fiber(int32_t tid, void *start_fn, void *arg)
{
	GuestFiber *f = &g_fibers[tid];
	uintptr_t base = g_stack_base + (uintptr_t)tid * GENMC_DETHV_FIBER_STACK_SIZE;
	uintptr_t top = (base + GENMC_DETHV_FIBER_STACK_SIZE) & ~(uintptr_t)15;
	uintptr_t *sp = (uintptr_t *)(top - 16);
	sp[0] = (uintptr_t)&guest_fiber_trampoline;
	sp[1] = 0;

	memset(&f->ctx, 0, sizeof(f->ctx));
	f->ctx.rsp = sp;
	f->ctx.mxcsr = 0x1f80;
	f->ctx.fcw = 0x037f;
	f->start_fn = start_fn;
	f->arg = arg;
	f->alloca_depth = 0;
	f->saved_errno = 0;
	f->noop_thread_depth = 0;

	if (g_tls_template && g_tls_stride > 0) {
		uint8_t *dst = (uint8_t *)(g_tls_base + (uintptr_t)tid * g_tls_stride);
		memcpy(dst, g_tls_template, g_tls_stride);
	}
}

static void guest_switch_from_mailbox(void)
{
	int32_t next = g_mb.next_tid;
	if (g_mb.init_fiber) {
		init_guest_fiber(next, (void *)(uintptr_t)g_mb.start_fn,
				 (void *)(uintptr_t)g_mb.start_arg);
		g_mb.init_fiber = 0;
	}
	int32_t prev = g_cur_tid;
	if (next != prev) {
		if (g_errno_addr)
			g_fibers[prev].saved_errno = *(volatile int *)g_errno_addr;
		g_cur_tid = next;
		if (g_errno_addr)
			*(volatile int *)g_errno_addr = g_fibers[next].saved_errno;
		genmc_guest_fiber_switch(&g_fibers[prev].ctx, &g_fibers[next].ctx);
	}
}

static void finish_current_thread(uint64_t ret_val)
{
	g_fibers[g_cur_tid].alloca_depth = 0;
	g_mb.action = GENMC_ACT_STOP;
	genmc_hc1(GENMC_HC_THREAD_FINISH, ret_val);
	if (g_mb.action == GENMC_ACT_SWITCH_RETURN || g_mb.action == GENMC_ACT_SWITCH_RETRY) {
		guest_switch_from_mailbox();
	}
	genmc_hc1(DETHV_HC_DONE, 0);
	for (;;) {
	}
}

static void guest_fiber_trampoline(void)
{
	int32_t tid = g_cur_tid;
	if (tid == 0) {
		void (*entry)(void) = (void (*)(void))g_fibers[0].start_fn;
		entry();
		finish_current_thread(0);
	} else {
		void *(*fn)(void *) = (void *(*)(void *))g_fibers[tid].start_fn;
		void *ret = fn(g_fibers[tid].arg);
		finish_current_thread((uint64_t)(uintptr_t)ret);
	}
}

/* ============================================================================
 * Instrumentation Runtime Hooks (called by NativeInstrumentPass IR)
 * ============================================================================ */

void __genmc_rt_load_bytes(void *ptr, void *out_buf, uint64_t size, int ord, uint32_t loc_id,
			   int allow_uninit);
void __genmc_rt_store_bytes(void *ptr, const void *in_buf, uint64_t size, int ord, uint32_t loc_id);

uint64_t __genmc_rt_load(void *ptr, uint32_t size, int ord, int atype, uint32_t loc_id,
			 int allow_uninit)
{
	uintptr_t p = (uintptr_t)ptr;
	if (!g_active || is_local_stack_or_tls(p) || (ord == 0 && is_const_rodata(p, size))) {
		uint64_t v = 0;
		memcpy(&v, ptr, size);
		return v;
	}

	int is_pow2 = (size == 1 || size == 2 || size == 4 || size == 8);
	int crosses_word = ((p & 7) + size > 8);
	if (ord == 0 && (!is_pow2 || crosses_word)) {
		uint64_t res = 0;
		__genmc_rt_load_bytes(ptr, &res, size, ord, loc_id, allow_uninit);
		return res;
	}

	for (;;) {
		g_mb.action = GENMC_ACT_CONTINUE;
		uint64_t r = genmc_hc6(GENMC_HC_LOAD, p, size, (uint64_t)ord, (uint64_t)atype,
				       loc_id, (uint64_t)allow_uninit);
		uint32_t act = g_mb.action;
		if (act == GENMC_ACT_CONTINUE)
			return r;
		if (act == GENMC_ACT_STOP)
			genmc_hc1(DETHV_HC_DONE, 0);
		uint64_t saved = g_mb.ret_val;
		guest_switch_from_mailbox();
		if (act == GENMC_ACT_SWITCH_RETURN)
			return saved;
	}
}

void __genmc_rt_load_bytes(void *ptr, void *out_buf, uint64_t size, int ord, uint32_t loc_id,
			   int allow_uninit)
{
	uintptr_t base = (uintptr_t)ptr;
	if (!g_active || is_local_stack_or_tls(base) || (ord == 0 && is_const_rodata(base, size))) {
		memcpy(out_buf, ptr, size);
		return;
	}
	uint8_t *dst = (uint8_t *)out_buf;
	uint64_t off = 0;
	while (off < size) {
		uintptr_t cur = base + off;
		uint64_t room = 8 - (cur & 7);
		uint64_t rem = size - off;
		uint32_t chunk = (uint32_t)(room < rem ? room : rem);
		if (chunk >= 8 && (cur & 7) == 0)
			chunk = 8;
		else if (chunk >= 4 && (cur & 3) == 0)
			chunk = 4;
		else if (chunk >= 2 && (cur & 1) == 0)
			chunk = 2;
		else
			chunk = 1;
		uint64_t v = __genmc_rt_load((void *)cur, chunk, ord, 1 /*Unsigned*/, loc_id,
					     allow_uninit);
		memcpy(dst + off, &v, chunk);
		off += chunk;
	}
}

void __genmc_rt_store(void *ptr, uint64_t val, uint32_t size, int ord, int atype, uint32_t loc_id)
{
	uintptr_t p = (uintptr_t)ptr;
	if (!g_active || is_local_stack_or_tls(p)) {
		memcpy(ptr, &val, size);
		return;
	}

	int is_pow2 = (size == 1 || size == 2 || size == 4 || size == 8);
	int crosses_word = ((p & 7) + size > 8);
	if (ord == 0 && (!is_pow2 || crosses_word)) {
		__genmc_rt_store_bytes(ptr, &val, size, ord, loc_id);
		return;
	}

	g_mb.action = GENMC_ACT_CONTINUE;
	genmc_hc6(GENMC_HC_STORE, p, val, size, (uint64_t)ord, (uint64_t)atype, loc_id);
	uint32_t act = g_mb.action;
	if (act == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (act != GENMC_ACT_CONTINUE)
		guest_switch_from_mailbox();
}

void __genmc_rt_store_bytes(void *ptr, const void *in_buf, uint64_t size, int ord, uint32_t loc_id)
{
	uintptr_t base = (uintptr_t)ptr;
	if (!g_active || is_local_stack_or_tls(base)) {
		memcpy(ptr, in_buf, size);
		return;
	}
	const uint8_t *src = (const uint8_t *)in_buf;
	uint64_t off = 0;
	while (off < size) {
		uintptr_t cur = base + off;
		uint64_t room = 8 - (cur & 7);
		uint64_t rem = size - off;
		uint32_t chunk = (uint32_t)(room < rem ? room : rem);
		if (chunk >= 8 && (cur & 7) == 0)
			chunk = 8;
		else if (chunk >= 4 && (cur & 3) == 0)
			chunk = 4;
		else if (chunk >= 2 && (cur & 1) == 0)
			chunk = 2;
		else
			chunk = 1;
		uint64_t v = 0;
		memcpy(&v, src + off, chunk);
		__genmc_rt_store((void *)cur, v, chunk, ord, 1 /*Unsigned*/, loc_id);
		off += chunk;
	}
}

static inline uint64_t mask_to_size(uint64_t v, uint32_t size)
{
	if (size >= 8)
		return v;
	return v & ((1ULL << (size * 8)) - 1);
}

uint64_t __genmc_rt_cmpxchg(void *ptr, uint64_t cmp_val, uint64_t new_val, uint32_t size,
			    int succ_ord, int fail_ord, int atype, uint8_t *ok_out,
			    uint32_t loc_id)
{
	uintptr_t p = (uintptr_t)ptr;
	if (!g_active || is_local_stack_or_tls(p)) {
		uint64_t old = 0;
		memcpy(&old, ptr, size);
		old = mask_to_size(old, size);
		cmp_val = mask_to_size(cmp_val, size);
		new_val = mask_to_size(new_val, size);
		int ok = (old == cmp_val);
		if (ok)
			memcpy(ptr, &new_val, size);
		*ok_out = (uint8_t)ok;
		return old;
	}

	GenMCCmpXchgReq req;
	req.ptr = p;
	req.cmp_val = cmp_val;
	req.new_val = new_val;
	req.size = size;
	req.succ_ord = succ_ord;
	req.fail_ord = fail_ord;
	req.atype = atype;
	req.loc_id = loc_id;
	req._pad = 0;

	for (;;) {
		g_mb.action = GENMC_ACT_CONTINUE;
		uint64_t r = genmc_hc1(GENMC_HC_CMPXCHG, (uint64_t)(uintptr_t)&req);
		uint32_t act = g_mb.action;
		if (act == GENMC_ACT_CONTINUE) {
			*ok_out = g_mb.ret_ok;
			return r;
		}
		if (act == GENMC_ACT_STOP)
			genmc_hc1(DETHV_HC_DONE, 0);
		uint64_t saved = g_mb.ret_val;
		uint8_t saved_ok = g_mb.ret_ok;
		guest_switch_from_mailbox();
		if (act == GENMC_ACT_SWITCH_RETURN) {
			*ok_out = saved_ok;
			return saved;
		}
	}
}

uint64_t __genmc_rt_atomicrmw_attr(void *ptr, uint64_t val, uint32_t size, int op, int ord,
				   int atype, uint32_t loc_id, uint32_t wattr)
{
	GenMCAtomicRMWReq req;
	req.ptr = (uintptr_t)ptr;
	req.val = val;
	req.size = size;
	req.op = op;
	req.ord = ord;
	req.atype = atype;
	req.loc_id = loc_id;
	req.wattr = wattr;

	for (;;) {
		g_mb.action = GENMC_ACT_CONTINUE;
		uint64_t r = genmc_hc1(GENMC_HC_ATOMICRMW, (uint64_t)(uintptr_t)&req);
		uint32_t act = g_mb.action;
		if (act == GENMC_ACT_CONTINUE)
			return r;
		if (act == GENMC_ACT_STOP)
			genmc_hc1(DETHV_HC_DONE, 0);
		uint64_t saved = g_mb.ret_val;
		guest_switch_from_mailbox();
		if (act == GENMC_ACT_SWITCH_RETURN)
			return saved;
	}
}

uint64_t __genmc_rt_atomicrmw(void *ptr, uint64_t val, uint32_t size, int op, int ord, int atype,
			      uint32_t loc_id)
{
	return __genmc_rt_atomicrmw_attr(ptr, val, size, op, ord, atype, loc_id, 0);
}

void __genmc_rt_noop_thread_enter(void)
{
	if (g_active && g_cur_tid >= 0 && g_cur_tid < (int32_t)GENMC_DETHV_MAX_THREADS)
		g_fibers[g_cur_tid].noop_thread_depth++;
}

void __genmc_rt_noop_thread_exit(void)
{
	if (g_active && g_cur_tid >= 0 && g_cur_tid < (int32_t)GENMC_DETHV_MAX_THREADS &&
	    g_fibers[g_cur_tid].noop_thread_depth > 0)
		g_fibers[g_cur_tid].noop_thread_depth--;
}

void __genmc_rt_unknown_extern(const char *sym_name)
{
	genmc_hc1(GENMC_HC_UNKNOWN_EXTERN, (uint64_t)(uintptr_t)sym_name);
	genmc_hc1(DETHV_HC_DONE, 1);
	for (;;) {
	}
}

void __genmc_rt_fence(int ord, uint32_t loc_id)
{
	if (!g_active)
		return;
	g_mb.action = GENMC_ACT_CONTINUE;
	genmc_hc2(GENMC_HC_FENCE, (uint64_t)ord, loc_id);
	if (g_mb.action == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (g_mb.action != GENMC_ACT_CONTINUE)
		guest_switch_from_mailbox();
}

void *__genmc_rt_memcpy(void *dst, const void *src, uint64_t len, uint32_t loc_id)
{
	if (len == 0)
		return dst;
	uintptr_t d = (uintptr_t)dst;
	uintptr_t s = (uintptr_t)src;
	if (!g_active || (is_local_stack_or_tls(d) &&
			  (is_local_stack_or_tls(s) || is_const_rodata(s, len)))) {
		memcpy(dst, src, len);
		return dst;
	}
	uint8_t *db = (uint8_t *)dst;
	const uint8_t *sb = (const uint8_t *)src;
	uint64_t i = 0;
	if (((d ^ s) & 7) == 0) {
		while (i < len && (((d + i) & 7) != 0)) {
			uint64_t v = __genmc_rt_load((void *)(sb + i), 1, 0, 1, loc_id, 1);
			__genmc_rt_store(db + i, v, 1, 0, 1, loc_id);
			++i;
		}
		while (i + 8 <= len) {
			uint64_t v = __genmc_rt_load((void *)(sb + i), 8, 0, 1, loc_id, 1);
			__genmc_rt_store(db + i, v, 8, 0, 1, loc_id);
			i += 8;
		}
	}
	for (; i < len; ++i) {
		uint64_t v = __genmc_rt_load((void *)(sb + i), 1, 0, 1, loc_id, 1);
		__genmc_rt_store(db + i, v, 1, 0, 1, loc_id);
	}
	return dst;
}

void *__genmc_rt_memmove(void *dst, const void *src, uint64_t len, uint32_t loc_id)
{
	if (len == 0 || dst == src)
		return dst;
	uintptr_t d = (uintptr_t)dst;
	uintptr_t s = (uintptr_t)src;
	if (!g_active || (is_local_stack_or_tls(d) && is_local_stack_or_tls(s))) {
		memmove(dst, src, len);
		return dst;
	}
	uint8_t sbuf[256];
	uint8_t *tmp = (len <= sizeof(sbuf)) ? sbuf : (uint8_t *)malloc(len);
	const uint8_t *sb = (const uint8_t *)src;
	uint8_t *db = (uint8_t *)dst;
	for (uint64_t i = 0; i < len; ++i)
		tmp[i] = (uint8_t)__genmc_rt_load((void *)(sb + i), 1, 0, 1, loc_id, 1);
	for (uint64_t i = 0; i < len; ++i)
		__genmc_rt_store(db + i, tmp[i], 1, 0, 1, loc_id);
	if (tmp != sbuf)
		free(tmp);
	return dst;
}

void *__genmc_rt_memset(void *dst, uint8_t val, uint64_t len, uint32_t loc_id)
{
	if (len == 0)
		return dst;
	uintptr_t d = (uintptr_t)dst;
	if (!g_active || is_local_stack_or_tls(d)) {
		memset(dst, val, len);
		return dst;
	}
	uint8_t *db = (uint8_t *)dst;
	uint64_t word = (uint64_t)val * 0x0101010101010101ULL;
	uint64_t i = 0;
	while (i < len && (((d + i) & 7) != 0)) {
		__genmc_rt_store(db + i, val, 1, 0, 1, loc_id);
		++i;
	}
	while (i + 8 <= len) {
		__genmc_rt_store(db + i, word, 8, 0, 1, loc_id);
		i += 8;
	}
	for (; i < len; ++i)
		__genmc_rt_store(db + i, val, 1, 0, 1, loc_id);
	return dst;
}

int __genmc_rt_bcmp(const void *s1, const void *s2, size_t n)
{
	const uint8_t *a = (const uint8_t *)s1;
	const uint8_t *b = (const uint8_t *)s2;
	for (size_t i = 0; i < n; ++i) {
		uint8_t va = (uint8_t)__genmc_rt_load((void *)(a + i), 1, 0, 1, 0, 0);
		uint8_t vb = (uint8_t)__genmc_rt_load((void *)(b + i), 1, 0, 1, 0, 0);
		if (va != vb)
			return (int)va - (int)vb;
	}
	return 0;
}

void *__genmc_rt_memchr(const void *s, int c, size_t n)
{
	const uint8_t *p = (const uint8_t *)s;
	uint8_t target = (uint8_t)c;
	for (size_t i = 0; i < n; ++i) {
		uint8_t v = (uint8_t)__genmc_rt_load((void *)(p + i), 1, 0, 1, 0, 0);
		if (v == target)
			return (void *)(p + i);
	}
	return NULL;
}

void *__genmc_rt_memrchr(const void *s, int c, size_t n)
{
	const uint8_t *p = (const uint8_t *)s;
	uint8_t target = (uint8_t)c;
	for (size_t i = n; i > 0; --i) {
		uint8_t v = (uint8_t)__genmc_rt_load((void *)(p + i - 1), 1, 0, 1, 0, 0);
		if (v == target)
			return (void *)(p + i - 1);
	}
	return NULL;
}

int __genmc_rt_strcmp(const char *s1, const char *s2)
{
	for (size_t i = 0;; ++i) {
		uint8_t va = (uint8_t)__genmc_rt_load((void *)(s1 + i), 1, 0, 1, 0, 0);
		uint8_t vb = (uint8_t)__genmc_rt_load((void *)(s2 + i), 1, 0, 1, 0, 0);
		if (va != vb || va == 0)
			return (int)va - (int)vb;
	}
}

int __genmc_rt_strncmp(const char *s1, const char *s2, size_t n)
{
	for (size_t i = 0; i < n; ++i) {
		uint8_t va = (uint8_t)__genmc_rt_load((void *)(s1 + i), 1, 0, 1, 0, 0);
		uint8_t vb = (uint8_t)__genmc_rt_load((void *)(s2 + i), 1, 0, 1, 0, 0);
		if (va != vb || va == 0)
			return (int)va - (int)vb;
	}
	return 0;
}

/* Frame allocas & TLS (zero-VMEXIT fast paths!) */
uint64_t __genmc_rt_frame_enter(void)
{
	return g_fibers[g_cur_tid].alloca_depth;
}

void __genmc_rt_frame_exit(uint64_t mark)
{
	if (g_fibers[g_cur_tid].alloca_depth <= mark)
		return;
	g_fibers[g_cur_tid].alloca_depth = mark;
	g_mb.action = GENMC_ACT_CONTINUE;
	genmc_hc1(GENMC_HC_FRAME_EXIT, mark);
	if (g_mb.action == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (g_mb.action != GENMC_ACT_CONTINUE)
		guest_switch_from_mailbox();
}

void *__genmc_rt_alloca(uint64_t size, uint64_t align, uint32_t loc_id)
{
	g_fibers[g_cur_tid].alloca_depth++;
	g_mb.action = GENMC_ACT_CONTINUE;
	uint64_t r = genmc_hc3(GENMC_HC_ALLOCA, size, align, loc_id);
	uint32_t act = g_mb.action;
	if (act == GENMC_ACT_CONTINUE)
		return (void *)(uintptr_t)r;
	if (act == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	uint64_t saved = g_mb.ret_val;
	guest_switch_from_mailbox();
	return (void *)(uintptr_t)saved;
}

void *__genmc_rt_tls_addr(uint64_t offset)
{
	return (void *)(g_tls_base + (uintptr_t)g_cur_tid * g_tls_stride + offset);
}

void __genmc_rt_rust_panic(void)
{
	genmc_hc0(GENMC_HC_RUST_PANIC);
	genmc_hc1(DETHV_HC_DONE, 0);
	for (;;) {
	}
}

void __genmc_rt_abort(void)
{
	genmc_hc0(GENMC_HC_ABORT);
	genmc_hc1(DETHV_HC_DONE, 0);
	for (;;) {
	}
}

/* ============================================================================
 * Allocator, Thread, Sync & __VERIFIER_* Hooks
 * ============================================================================ */

static void *guest_malloc_impl(uint64_t size, uint64_t align, int zeroed)
{
	g_mb.action = GENMC_ACT_CONTINUE;
	uint64_t r = genmc_hc2(GENMC_HC_MALLOC, size, align);
	uint32_t act = g_mb.action;
	void *ptr = (void *)(uintptr_t)r;
	if (act == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (act != GENMC_ACT_CONTINUE) {
		ptr = (void *)(uintptr_t)g_mb.ret_val;
		guest_switch_from_mailbox();
	}
	if (zeroed && ptr)
		__genmc_rt_memset(ptr, 0, size, 0);
	return ptr;
}

static void guest_free_impl(void *ptr)
{
	if (!ptr)
		return;
	g_mb.action = GENMC_ACT_CONTINUE;
	genmc_hc1(GENMC_HC_FREE, (uint64_t)(uintptr_t)ptr);
	if (g_mb.action == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (g_mb.action != GENMC_ACT_CONTINUE)
		guest_switch_from_mailbox();
}

void *__VERIFIER_malloc(uint64_t size)
{
	return guest_malloc_impl(size, 16, 0);
}

void *__VERIFIER_malloc_aligned(uint64_t align, uint64_t size)
{
	return guest_malloc_impl(size, align, 0);
}

void *__VERIFIER_palloc(uint64_t size)
{
	return guest_malloc_impl(size, 16, 0);
}

void __VERIFIER_free(void *ptr)
{
	guest_free_impl(ptr);
}

void *__rust_alloc(uint64_t size, uint64_t align)
{
	return guest_malloc_impl(size, align, 0);
}

void *__rust_alloc_zeroed(uint64_t size, uint64_t align)
{
	return guest_malloc_impl(size, align, 1);
}

void __rust_dealloc(void *ptr, uint64_t size, uint64_t align)
{
	(void)size;
	(void)align;
	guest_free_impl(ptr);
}

void *__rust_realloc(void *ptr, uint64_t old_size, uint64_t align, uint64_t new_size)
{
	if (!ptr)
		return guest_malloc_impl(new_size ? new_size : 1, align ? align : 16, 0);
	if (new_size == 0) {
		guest_free_impl(ptr);
		return NULL;
	}
	void *np = guest_malloc_impl(new_size, align ? align : 16, 0);
	if (!np)
		return NULL;
	uint64_t copy_len = old_size < new_size ? old_size : new_size;
	if (copy_len > 0)
		__genmc_rt_memcpy(np, ptr, copy_len, 0);
	guest_free_impl(ptr);
	return np;
}

void *__genmc_rt_realloc(void *ptr, uint64_t new_size)
{
	if (!ptr)
		return guest_malloc_impl(new_size ? new_size : 1, 16, 0);
	if (new_size == 0) {
		guest_free_impl(ptr);
		return NULL;
	}
	uint64_t old_size = genmc_hc1(GENMC_HC_QUERY_ALLOC_SIZE, (uint64_t)(uintptr_t)ptr);
	void *np = guest_malloc_impl(new_size, 16, 0);
	if (!np)
		return NULL;
	uint64_t copy_len = old_size < new_size ? old_size : new_size;
	if (copy_len > 0)
		__genmc_rt_memcpy(np, ptr, copy_len, 0);
	guest_free_impl(ptr);
	return np;
}

void *_Znwm(uint64_t size)
{
	return guest_malloc_impl(size, 16, 0);
}

void _ZdlPv(void *ptr)
{
	guest_free_impl(ptr);
}

/* Threads */
int32_t __VERIFIER_thread_create(void *attr, void *fn, void *arg)
{
	if (g_active && g_fibers[g_cur_tid].noop_thread_depth > 0)
		return GENMC_NOOP_THREAD_TID;
	g_mb.action = GENMC_ACT_CONTINUE;
	uint64_t r = genmc_hc4(GENMC_HC_THREAD_CREATE, (uint64_t)(uintptr_t)attr,
			       (uint64_t)(uintptr_t)fn, (uint64_t)(uintptr_t)arg, (uint64_t)-1LL);
	uint32_t act = g_mb.action;
	if (act == GENMC_ACT_CONTINUE)
		return (int32_t)r;
	if (act == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	int32_t saved = (int32_t)g_mb.ret_val;
	guest_switch_from_mailbox();
	return saved;
}

int32_t __VERIFIER_thread_create_symmetric(void *attr, void *fn, void *arg, int32_t symm)
{
	if (g_active && g_fibers[g_cur_tid].noop_thread_depth > 0)
		return GENMC_NOOP_THREAD_TID;
	g_mb.action = GENMC_ACT_CONTINUE;
	uint64_t r = genmc_hc4(GENMC_HC_THREAD_CREATE, (uint64_t)(uintptr_t)attr,
			       (uint64_t)(uintptr_t)fn, (uint64_t)(uintptr_t)arg, (uint64_t)symm);
	uint32_t act = g_mb.action;
	if (act == GENMC_ACT_CONTINUE)
		return (int32_t)r;
	if (act == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	int32_t saved = (int32_t)g_mb.ret_val;
	guest_switch_from_mailbox();
	return saved;
}

void *__VERIFIER_thread_join(int64_t tid)
{
	if ((int32_t)(uint32_t)tid == GENMC_NOOP_THREAD_TID)
		return NULL;
	for (;;) {
		g_mb.action = GENMC_ACT_CONTINUE;
		uint64_t r = genmc_hc1(GENMC_HC_THREAD_JOIN, (uint64_t)tid);
		uint32_t act = g_mb.action;
		if (act == GENMC_ACT_CONTINUE)
			return (void *)(uintptr_t)r;
		if (act == GENMC_ACT_STOP)
			genmc_hc1(DETHV_HC_DONE, 0);
		uint64_t saved = g_mb.ret_val;
		guest_switch_from_mailbox();
		if (act == GENMC_ACT_SWITCH_RETURN)
			return (void *)(uintptr_t)saved;
	}
}

void __VERIFIER_thread_exit(void *retval)
{
	finish_current_thread((uint64_t)(uintptr_t)retval);
}

int32_t __VERIFIER_thread_self(void)
{
	return g_cur_tid;
}

int32_t __VERIFIER_atexit(void *fn)
{
	(void)fn;
	return 0;
}

/* Mutexes & Barriers */
static int32_t guest_blocking_hc2(uint64_t nr, uint64_t a1, uint64_t a2)
{
	for (;;) {
		g_mb.action = GENMC_ACT_CONTINUE;
		uint64_t r = genmc_hc2(nr, a1, a2);
		uint32_t act = g_mb.action;
		if (act == GENMC_ACT_CONTINUE)
			return (int32_t)r;
		if (act == GENMC_ACT_STOP)
			genmc_hc1(DETHV_HC_DONE, 0);
		int32_t saved = (int32_t)g_mb.ret_val;
		guest_switch_from_mailbox();
		if (act == GENMC_ACT_SWITCH_RETURN)
			return saved;
	}
}

int32_t __VERIFIER_mutex_init(void *lock, void *attr)
{
	return guest_blocking_hc2(GENMC_HC_MUTEX_INIT, (uint64_t)(uintptr_t)lock,
				  (uint64_t)(uintptr_t)attr);
}

int32_t __VERIFIER_mutex_lock(void *lock)
{
	return guest_blocking_hc2(GENMC_HC_MUTEX_LOCK, (uint64_t)(uintptr_t)lock, 4);
}

int32_t __VERIFIER_mutex_unlock(void *lock)
{
	return guest_blocking_hc2(GENMC_HC_MUTEX_UNLOCK, (uint64_t)(uintptr_t)lock, 4);
}

int32_t __VERIFIER_mutex_trylock(void *lock)
{
	return guest_blocking_hc2(GENMC_HC_MUTEX_TRYLOCK, (uint64_t)(uintptr_t)lock, 4);
}

int32_t __VERIFIER_mutex_destroy(void *lock)
{
	return guest_blocking_hc2(GENMC_HC_MUTEX_DESTROY, (uint64_t)(uintptr_t)lock, 0);
}

uint8_t __VERIFIER_mutex_lock_u8(void *lock)
{
	return (uint8_t)guest_blocking_hc2(GENMC_HC_MUTEX_LOCK, (uint64_t)(uintptr_t)lock, 1);
}

uint8_t __VERIFIER_mutex_unlock_u8(void *lock)
{
	return (uint8_t)guest_blocking_hc2(GENMC_HC_MUTEX_UNLOCK, (uint64_t)(uintptr_t)lock, 1);
}

uint8_t __VERIFIER_mutex_trylock_u8(void *lock)
{
	return (uint8_t)guest_blocking_hc2(GENMC_HC_MUTEX_TRYLOCK, (uint64_t)(uintptr_t)lock, 1);
}

int32_t __VERIFIER_barrier_init(void *barrier, void *attr, uint32_t count)
{
	g_mb.action = GENMC_ACT_CONTINUE;
	uint64_t r = genmc_hc3(GENMC_HC_BARRIER_INIT, (uint64_t)(uintptr_t)barrier,
			       (uint64_t)(uintptr_t)attr, count);
	if (g_mb.action == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (g_mb.action != GENMC_ACT_CONTINUE) {
		int32_t saved = (int32_t)g_mb.ret_val;
		guest_switch_from_mailbox();
		return saved;
	}
	return (int32_t)r;
}

int32_t __VERIFIER_barrier_wait(void *barrier)
{
	return guest_blocking_hc2(GENMC_HC_BARRIER_WAIT, (uint64_t)(uintptr_t)barrier, 0);
}

int32_t __VERIFIER_barrier_destroy(void *barrier)
{
	return guest_blocking_hc2(GENMC_HC_BARRIER_DESTROY, (uint64_t)(uintptr_t)barrier, 0);
}

/* Verification primitives */
static void guest_void_hc1(uint64_t nr, uint64_t a1)
{
	g_mb.action = GENMC_ACT_CONTINUE;
	genmc_hc1(nr, a1);
	if (g_mb.action == GENMC_ACT_STOP)
		genmc_hc1(DETHV_HC_DONE, 0);
	else if (g_mb.action != GENMC_ACT_CONTINUE)
		guest_switch_from_mailbox();
}

void __VERIFIER_assume(int32_t cond)
{
	guest_void_hc1(GENMC_HC_ASSUME, (uint64_t)(int64_t)cond);
}

void __VERIFIER_assert_fail(const char *msg)
{
	genmc_hc1(GENMC_HC_ASSERT_FAIL, (uint64_t)(uintptr_t)msg);
	genmc_hc1(DETHV_HC_DONE, 0);
	for (;;) {
	}
}

int32_t __VERIFIER_nondet_int(void)
{
	return (int32_t)genmc_hc0(GENMC_HC_NONDET_INT);
}

void __VERIFIER_spin_start(void) { guest_void_hc1(GENMC_HC_SPIN_START, 0); }
void __VERIFIER_spin_end(int32_t cond) { guest_void_hc1(GENMC_HC_SPIN_END, (uint64_t)(int64_t)cond); }
void __VERIFIER_loop_begin(void) { guest_void_hc1(GENMC_HC_LOOP_BEGIN, 0); }
int32_t __VERIFIER_opt_begin(void) { return (int32_t)genmc_hc0(GENMC_HC_OPT_BEGIN); }
void __VERIFIER_faiZNE_spin_end(void) { guest_void_hc1(GENMC_HC_FAIZNE_SPIN_END, 0); }
void __VERIFIER_lockZNE_spin_end(void) { guest_void_hc1(GENMC_HC_LOCKZNE_SPIN_END, 0); }
void __VERIFIER_kill_thread(int32_t cond) { guest_void_hc1(GENMC_HC_KILL_THREAD, (uint64_t)(int64_t)cond); }
void __VERIFIER_annotate_begin(int64_t m) { (void)m; }
void __VERIFIER_annotate_end(int64_t m) { (void)m; }

void *__VERIFIER_hazptr_alloc(void)
{
	return (void *)(uintptr_t)genmc_hc3(GENMC_HC_HAZPTR_OP, GENMC_HAZPTR_ALLOC, 0, 0);
}
void __VERIFIER_hazptr_protect(void *hp, void *ptr)
{
	genmc_hc3(GENMC_HC_HAZPTR_OP, GENMC_HAZPTR_PROTECT, (uint64_t)(uintptr_t)hp,
		  (uint64_t)(uintptr_t)ptr);
}
void __VERIFIER_hazptr_clear(void *hp)
{
	genmc_hc3(GENMC_HC_HAZPTR_OP, GENMC_HAZPTR_CLEAR, (uint64_t)(uintptr_t)hp, 0);
}
void __VERIFIER_hazptr_free(void *hp)
{
	genmc_hc3(GENMC_HC_HAZPTR_OP, GENMC_HAZPTR_FREE, (uint64_t)(uintptr_t)hp, 0);
}
void __VERIFIER_hazptr_retire(void *ptr)
{
	genmc_hc3(GENMC_HC_HAZPTR_OP, GENMC_HAZPTR_RETIRE, (uint64_t)(uintptr_t)ptr, 0);
}

/* Exact native Ring-3 pure-compute crypto & GF(256) intrinsics */
static inline uint32_t guest_rotr32(uint32_t x, unsigned n)
{
	return (x >> n) | (x << (32 - n));
}

void __VERIFIER_sha256_compress(void *state_ptr, const void *blocks_ptr, uint64_t num_blocks)
{
	static const uint32_t K[64] = {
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
	if (num_blocks == 0)
		return;
	uint32_t state[8];
	__genmc_rt_load_bytes(state_ptr, state, 32, 0, 0, 0);
	const uint8_t *base = (const uint8_t *)blocks_ptr;
	for (uint64_t b = 0; b < num_blocks; ++b) {
		uint8_t blk[64];
		__genmc_rt_load_bytes((void *)(base + b * 64), blk, 64, 0, 0, 0);
		uint32_t w[64];
		for (size_t i = 0; i < 16; ++i) {
			w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
			       ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
		}
		for (size_t i = 16; i < 64; ++i) {
			uint32_t s0 = guest_rotr32(w[i - 15], 7) ^ guest_rotr32(w[i - 15], 18) ^
				      (w[i - 15] >> 3);
			uint32_t s1 = guest_rotr32(w[i - 2], 17) ^ guest_rotr32(w[i - 2], 19) ^
				      (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = state[0], b0 = state[1], c = state[2], d = state[3];
		uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
		for (size_t i = 0; i < 64; ++i) {
			uint32_t S1 = guest_rotr32(e, 6) ^ guest_rotr32(e, 11) ^
				      guest_rotr32(e, 25);
			uint32_t ch = (e & f) ^ ((~e) & g);
			uint32_t temp1 = h + S1 + ch + K[i] + w[i];
			uint32_t S0 = guest_rotr32(a, 2) ^ guest_rotr32(a, 13) ^
				      guest_rotr32(a, 22);
			uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
			uint32_t temp2 = S0 + maj;
			h = g; g = f; f = e; e = d + temp1;
			d = c; c = b0; b0 = a; a = temp1 + temp2;
		}
		state[0] += a; state[1] += b0; state[2] += c; state[3] += d;
		state[4] += e; state[5] += f; state[6] += g; state[7] += h;
	}
	__genmc_rt_store_bytes(state_ptr, state, 32, 0, 0);
}

static void guest_blake3_g(uint32_t state[16], size_t a, size_t b, size_t c, size_t d,
			   uint32_t mx, uint32_t my)
{
	state[a] = state[a] + state[b] + mx;
	state[d] = guest_rotr32(state[d] ^ state[a], 16);
	state[c] = state[c] + state[d];
	state[b] = guest_rotr32(state[b] ^ state[c], 12);
	state[a] = state[a] + state[b] + my;
	state[d] = guest_rotr32(state[d] ^ state[a], 8);
	state[c] = state[c] + state[d];
	state[b] = guest_rotr32(state[b] ^ state[c], 7);
}

static void guest_blake3_compress_pre(uint32_t state[16], const uint32_t cv[8],
				      const uint8_t block[64], uint8_t block_len, uint64_t counter,
				      uint8_t flags)
{
	static const uint32_t IV[8] = {
		0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
		0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
	};
	static const uint8_t MSG_SCHEDULE[7][16] = {
		{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
		{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
		{3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
		{10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
		{12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
		{9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
		{11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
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
	state[14] = (uint32_t)block_len;
	state[15] = (uint32_t)flags;
	for (size_t r = 0; r < 7; ++r) {
		const uint8_t *s = MSG_SCHEDULE[r];
		guest_blake3_g(state, 0, 4, 8, 12, m[s[0]], m[s[1]]);
		guest_blake3_g(state, 1, 5, 9, 13, m[s[2]], m[s[3]]);
		guest_blake3_g(state, 2, 6, 10, 14, m[s[4]], m[s[5]]);
		guest_blake3_g(state, 3, 7, 11, 15, m[s[6]], m[s[7]]);
		guest_blake3_g(state, 0, 5, 10, 15, m[s[8]], m[s[9]]);
		guest_blake3_g(state, 1, 6, 11, 12, m[s[10]], m[s[11]]);
		guest_blake3_g(state, 2, 7, 8, 13, m[s[12]], m[s[13]]);
		guest_blake3_g(state, 3, 4, 9, 14, m[s[14]], m[s[15]]);
	}
}

void __VERIFIER_blake3_compress_in_place(void *cv_ptr, const void *block_ptr, uint8_t block_len,
					 uint64_t counter, uint8_t flags)
{
	uint32_t cv[8];
	uint8_t blk[64];
	__genmc_rt_load_bytes(cv_ptr, cv, 32, 0, 0, 0);
	__genmc_rt_load_bytes((void *)block_ptr, blk, 64, 0, 0, 0);
	uint32_t state[16];
	guest_blake3_compress_pre(state, cv, blk, block_len, counter, flags);
	for (size_t i = 0; i < 8; ++i)
		cv[i] = state[i] ^ state[i + 8];
	__genmc_rt_store_bytes(cv_ptr, cv, 32, 0, 0);
}

void __VERIFIER_blake3_compress_xof(void *out_ptr, const void *cv_ptr, const void *block_ptr,
				    uint8_t block_len, uint64_t counter, uint8_t flags)
{
	uint32_t cv[8];
	uint8_t blk[64];
	__genmc_rt_load_bytes((void *)cv_ptr, cv, 32, 0, 0, 0);
	__genmc_rt_load_bytes((void *)block_ptr, blk, 64, 0, 0, 0);
	uint32_t state[16];
	guest_blake3_compress_pre(state, cv, blk, block_len, counter, flags);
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
	__genmc_rt_store_bytes(out_ptr, out, 64, 0, 0);
}

static uint8_t g_gf256_table[256][256];
static int g_gf256_ready = 0;

static void init_gf256_table(void)
{
	if (g_gf256_ready)
		return;
	uint8_t log_t[256] = {0};
	uint8_t exp_t[510] = {0};
	unsigned b = 1;
	for (unsigned l = 0; l < 255; ++l) {
		log_t[b] = (uint8_t)l;
		b <<= 1;
		if (b >= 256)
			b = (b - 256) ^ 29u;
	}
	for (unsigned i = 1; i < 256; ++i) {
		unsigned l = log_t[i];
		exp_t[l] = (uint8_t)i;
		exp_t[l + 255] = (uint8_t)i;
	}
	for (unsigned a = 0; a < 256; ++a) {
		for (unsigned c = 0; c < 256; ++c) {
			g_gf256_table[a][c] = (a == 0 || c == 0)
						      ? 0
						      : exp_t[(unsigned)log_t[a] +
							      (unsigned)log_t[c]];
		}
	}
	g_gf256_ready = 1;
}

void __VERIFIER_gf256_mul_slice(uint8_t coeff, const void *in_ptr, uint64_t in_len, void *out_ptr,
				uint64_t out_len)
{
	(void)out_len;
	if (in_len == 0)
		return;
	uint8_t s_in[2048], s_out[2048];
	uint8_t *out_buf = (in_len <= sizeof(s_out)) ? s_out : (uint8_t *)malloc(in_len);
	if (coeff == 0) {
		memset(out_buf, 0, in_len);
	} else {
		uint8_t *in_buf = (in_len <= sizeof(s_in)) ? s_in : (uint8_t *)malloc(in_len);
		__genmc_rt_load_bytes((void *)in_ptr, in_buf, in_len, 0, 0, 0);
		const uint8_t *row = g_gf256_table[coeff];
		for (uint64_t i = 0; i < in_len; ++i)
			out_buf[i] = row[in_buf[i]];
		if (in_buf != s_in)
			free(in_buf);
	}
	__genmc_rt_store_bytes(out_ptr, out_buf, in_len, 0, 0);
	if (out_buf != s_out)
		free(out_buf);
}

void __VERIFIER_gf256_mul_slice_xor(uint8_t coeff, const void *in_ptr, uint64_t in_len,
				    void *out_ptr, uint64_t out_len)
{
	(void)out_len;
	if (in_len == 0 || coeff == 0)
		return;
	uint8_t s_in[2048], s_out[2048];
	uint8_t *in_buf = (in_len <= sizeof(s_in)) ? s_in : (uint8_t *)malloc(in_len);
	uint8_t *out_buf = (in_len <= sizeof(s_out)) ? s_out : (uint8_t *)malloc(in_len);
	__genmc_rt_load_bytes((void *)in_ptr, in_buf, in_len, 0, 0, 0);
	__genmc_rt_load_bytes(out_ptr, out_buf, in_len, 0, 0, 0);
	const uint8_t *row = g_gf256_table[coeff];
	for (uint64_t i = 0; i < in_len; ++i)
		out_buf[i] ^= row[in_buf[i]];
	__genmc_rt_store_bytes(out_ptr, out_buf, in_len, 0, 0);
	if (in_buf != s_in)
		free(in_buf);
	if (out_buf != s_out)
		free(out_buf);
}

/* Weak stub for Rust personality symbol (unreachable under -C panic=abort) */
__attribute__((weak)) int rust_eh_personality(void) { return 0; }

/* ============================================================================
 * Guest Entrypoint: Map Arenas -> Init Host -> DetHV Snapshot -> Run Test
 * ============================================================================ */

static int cmp_rodata(const void *a, const void *b)
{
	const RodataRange *ra = (const RodataRange *)a;
	const RodataRange *rb = (const RodataRange *)b;
	if (ra->start < rb->start)
		return -1;
	if (ra->start > rb->start)
		return 1;
	return 0;
}

static uint64_t align_up_u64(uint64_t v, uint64_t a)
{
	return (v + a - 1) & ~(a - 1);
}

int main(void)
{
	/* Record main Linux stack bounds so guest startup/locals bypass VMEXITs */
	uintptr_t sp = 0;
	__asm__ __volatile__("movq %%rsp, %0" : "=r"(sp));
	g_main_stack_hi = (sp + 0x20000ULL) & ~0xFFFULL;
	g_main_stack_lo = (g_main_stack_hi > 8ULL * 1024 * 1024)
				  ? (g_main_stack_hi - 8ULL * 1024 * 1024)
				  : 0;

	/* Map demand-paged guest arenas via DetHV Linux mmap */
	void *heap = mmap(NULL, GENMC_DETHV_HEAP_SIZE, PROT_READ | PROT_WRITE,
			  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	void *auto_a = mmap(NULL, GENMC_DETHV_AUTO_SIZE, PROT_READ | PROT_WRITE,
			    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	size_t stack_sz = (size_t)GENMC_DETHV_MAX_THREADS * GENMC_DETHV_FIBER_STACK_SIZE;
	void *stacks = mmap(NULL, stack_sz, PROT_READ | PROT_WRITE,
			    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	g_tls_stride = align_up_u64(__genmc_tls_block_size > 64 ? __genmc_tls_block_size : 64, 64);
	size_t tls_sz = (size_t)GENMC_DETHV_MAX_THREADS * g_tls_stride;
	void *tls = mmap(NULL, tls_sz, PROT_READ | PROT_WRITE,
			 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

	if (heap == MAP_FAILED || auto_a == MAP_FAILED || stacks == MAP_FAILED ||
	    tls == MAP_FAILED) {
		genmc_hc1(DETHV_HC_DONE, 2);
		return 2;
	}

	g_heap_base = (uintptr_t)heap;
	g_heap_end = g_heap_base + GENMC_DETHV_HEAP_SIZE;
	g_auto_base = (uintptr_t)auto_a;
	g_auto_end = g_auto_base + GENMC_DETHV_AUTO_SIZE;
	g_stack_base = (uintptr_t)stacks;
	g_stack_end = g_stack_base + stack_sz;
	g_tls_base = (uintptr_t)tls;
	g_tls_end = g_tls_base + tls_sz;
	g_errno_addr = (uintptr_t)&errno;
	g_environ_addr = (uintptr_t)&environ;
	init_gf256_table();

	/* Build TLS initializer template & sorted .rodata range table */
	g_tls_template = (uint8_t *)calloc(1, g_tls_stride);
	size_t const_cnt = 0;
	for (uint64_t i = 0; i < __genmc_global_count; ++i) {
		const GenMCGlobalDescGuest *g = &__genmc_global_table[i];
		if (g->is_tls_init) {
			if (g->tls_offset + g->size <= g_tls_stride && g->addr)
				memcpy(g_tls_template + g->tls_offset, (const void *)(uintptr_t)g->addr,
				       g->size);
		} else if (g->is_const) {
			const_cnt++;
		}
	}
	if (const_cnt > 0) {
		g_rodata = (RodataRange *)malloc(const_cnt * sizeof(RodataRange));
		size_t k = 0;
		for (uint64_t i = 0; i < __genmc_global_count; ++i) {
			const GenMCGlobalDescGuest *g = &__genmc_global_table[i];
			if (!g->is_tls_init && g->is_const && g->addr && g->size > 0) {
				g_rodata[k].start = (uintptr_t)g->addr;
				g_rodata[k].end = (uintptr_t)g->addr + g->size;
				k++;
			}
		}
		g_rodata_count = k;
		qsort(g_rodata, g_rodata_count, sizeof(RodataRange), cmp_rodata);
	}

	/* Register memory layout & descriptor tables with host GenMCDriver */
	GenMCGuestInitInfo info;
	memset(&info, 0, sizeof(info));
	info.mailbox_vaddr = (uint64_t)(uintptr_t)&g_mb;
	info.heap_base = g_heap_base;
	info.heap_size = GENMC_DETHV_HEAP_SIZE;
	info.auto_base = g_auto_base;
	info.auto_size = GENMC_DETHV_AUTO_SIZE;
	info.stack_arena_base = g_stack_base;
	info.stack_arena_size = stack_sz;
	info.main_stack_lo = g_main_stack_lo;
	info.main_stack_hi = g_main_stack_hi;
	info.tls_arena_base = g_tls_base;
	info.tls_arena_size = tls_sz;
	info.tls_stride = g_tls_stride;
	info.global_table_vaddr = (uint64_t)(uintptr_t)&__genmc_global_table[0];
	info.global_count = __genmc_global_count;
	info.func_table_vaddr = (uint64_t)(uintptr_t)&__genmc_func_table[0];
	info.func_count = __genmc_func_count;
	info.entry_table_vaddr = (uint64_t)(uintptr_t)&__genmc_entry_table[0];
	info.entry_count = __genmc_entry_count;

	genmc_hc1(GENMC_HC_INIT, (uint64_t)(uintptr_t)&info);

	/* Pause here so DetHV captures the clean base snapshot ONCE! */
	genmc_hc0(DETHV_HC_SNAPSHOT);

	/* Every GenMC execution resumes right here after dethv_snapshot_restore() */
	uint32_t idx = g_mb.test_idx;
	if (idx >= __genmc_entry_count) {
		genmc_hc1(DETHV_HC_DONE, 3);
		return 3;
	}

	/* Always initialize Fiber 0 so switching back to thread 0 later works */
	init_guest_fiber(0, (void *)(uintptr_t)__genmc_entry_table[idx], NULL);

	int32_t first_tid = g_mb.next_tid;
	if (first_tid < 0 || first_tid >= (int32_t)GENMC_DETHV_MAX_THREADS)
		first_tid = 0;
	if (first_tid != 0 && g_mb.init_fiber) {
		init_guest_fiber(first_tid, (void *)(uintptr_t)g_mb.start_fn,
				 (void *)(uintptr_t)g_mb.start_arg);
		g_mb.init_fiber = 0;
	}

	g_cur_tid = first_tid;
	if (g_errno_addr)
		*(volatile int *)g_errno_addr = 0;
	g_active = 1;
	genmc_guest_fiber_switch(&g_driver_ctx, &g_fibers[first_tid].ctx);

	genmc_hc1(DETHV_HC_DONE, 0);
	return 0;
}
