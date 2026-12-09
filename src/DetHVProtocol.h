/*
 * RustMC / GenMC -- Shared Host <-> DetHV Guest Hypercall Protocol.
 *
 * Included by both the guest runtime (DetHVGuestRuntime.c, compiled into the
 * KVM guest ELF) and the host execution engine (DetHVExecutionEngine.cpp).
 */

#ifndef __GENMC_DETHV_PROTOCOL_H__
#define __GENMC_DETHV_PROTOCOL_H__

#include <stdint.h>

/* Hypercall numbers in DetHV's custom range (0x44455410..0x444554FF) */
#define GENMC_HC_INIT             0x44455410ULL
#define GENMC_HC_LOAD             0x44455411ULL
#define GENMC_HC_STORE            0x44455412ULL
#define GENMC_HC_CMPXCHG          0x44455413ULL
#define GENMC_HC_ATOMICRMW        0x44455414ULL
#define GENMC_HC_FENCE            0x44455415ULL
#define GENMC_HC_ALLOCA           0x44455416ULL
#define GENMC_HC_FRAME_EXIT       0x44455417ULL
#define GENMC_HC_MALLOC           0x44455418ULL
#define GENMC_HC_FREE             0x44455419ULL
#define GENMC_HC_QUERY_ALLOC_SIZE 0x4445541AULL
#define GENMC_HC_THREAD_CREATE    0x4445541BULL
#define GENMC_HC_THREAD_JOIN      0x4445541CULL
#define GENMC_HC_THREAD_FINISH    0x4445541DULL
#define GENMC_HC_MUTEX_INIT       0x4445541EULL
#define GENMC_HC_MUTEX_LOCK       0x4445541FULL
#define GENMC_HC_MUTEX_UNLOCK     0x44455420ULL
#define GENMC_HC_MUTEX_TRYLOCK    0x44455421ULL
#define GENMC_HC_MUTEX_DESTROY    0x44455422ULL
#define GENMC_HC_BARRIER_INIT     0x44455423ULL
#define GENMC_HC_BARRIER_WAIT     0x44455424ULL
#define GENMC_HC_BARRIER_DESTROY  0x44455425ULL
#define GENMC_HC_ASSUME           0x44455426ULL
#define GENMC_HC_ASSERT_FAIL      0x44455427ULL
#define GENMC_HC_NONDET_INT       0x44455428ULL
#define GENMC_HC_SPIN_START       0x44455429ULL
#define GENMC_HC_SPIN_END         0x4445542AULL
#define GENMC_HC_LOOP_BEGIN       0x4445542BULL
#define GENMC_HC_OPT_BEGIN        0x4445542CULL
#define GENMC_HC_FAIZNE_SPIN_END  0x4445542DULL
#define GENMC_HC_LOCKZNE_SPIN_END 0x4445542EULL
#define GENMC_HC_KILL_THREAD      0x4445542FULL
#define GENMC_HC_HAZPTR_OP        0x44455430ULL
#define GENMC_HC_RUST_PANIC       0x44455431ULL
#define GENMC_HC_ABORT            0x44455432ULL
#define GENMC_HC_UNKNOWN_EXTERN   0x44455433ULL

/* Sentinel TID returned for threads suppressed by --noop-threads */
#define GENMC_NOOP_THREAD_TID     0x7FFF0000

/* Hazard pointer sub-ops for GENMC_HC_HAZPTR_OP */
#define GENMC_HAZPTR_ALLOC   0
#define GENMC_HAZPTR_PROTECT 1
#define GENMC_HAZPTR_CLEAR   2
#define GENMC_HAZPTR_FREE    3
#define GENMC_HAZPTR_RETIRE  4

/* Scheduler actions returned by host via GenMCGuestMailbox::action */
#define GENMC_ACT_CONTINUE      0U /* Stay on current fiber, return ret_val */
#define GENMC_ACT_SWITCH_RETURN 1U /* Switch to next_tid; return ret_val when resumed */
#define GENMC_ACT_SWITCH_RETRY  2U /* Switch to next_tid; retry hypercall when resumed */
#define GENMC_ACT_STOP          3U /* Halt execution cleanly */

/* Guest arena defaults */
#define GENMC_DETHV_MAX_THREADS      64U
#define GENMC_DETHV_FIBER_STACK_SIZE (512ULL * 1024ULL)       /* 512 KiB per fiber (demand-paged) */
#define GENMC_DETHV_HEAP_SIZE        (256ULL * 1024ULL * 1024ULL) /* 256 MiB virtual (demand-paged) */
#define GENMC_DETHV_AUTO_SIZE        (64ULL * 1024ULL * 1024ULL)  /* 64 MiB virtual (demand-paged) */

/* Shared guest <-> host mailbox (allocated in guest BSS, address sent in GENMC_HC_INIT) */
typedef struct {
	uint32_t test_idx;   /* Written by host before each dethv_run() */
	uint32_t action;     /* GENMC_ACT_* written by host on hypercall */
	int32_t  next_tid;   /* Next thread id for GENMC_ACT_SWITCH_* */
	uint32_t init_fiber; /* 1 if next_tid needs guest fiber stack/TLS init */
	uint64_t start_fn;   /* Guest start_routine for newly spawned thread */
	uint64_t start_arg;  /* Guest arg for newly spawned thread */
	uint64_t ret_val;    /* Hypercall return value */
	uint8_t  ret_ok;     /* Secondary boolean result (cmpxchg ok) */
	uint8_t  _pad[7];
} GenMCGuestMailbox;

/* Guest -> host init descriptor passed once to GENMC_HC_INIT before dethv_snapshot() */
typedef struct {
	uint64_t mailbox_vaddr;
	uint64_t heap_base;
	uint64_t heap_size;
	uint64_t auto_base;
	uint64_t auto_size;
	uint64_t stack_arena_base;
	uint64_t stack_arena_size;
	uint64_t main_stack_lo;
	uint64_t main_stack_hi;
	uint64_t tls_arena_base;
	uint64_t tls_arena_size;
	uint64_t tls_stride;
	uint64_t global_table_vaddr;
	uint64_t global_count;
	uint64_t func_table_vaddr;
	uint64_t func_count;
	uint64_t entry_table_vaddr;
	uint64_t entry_count;
} GenMCGuestInitInfo;

/* Request structs for hypercalls with >6 parameters */
typedef struct {
	uint64_t ptr;
	uint64_t cmp_val;
	uint64_t new_val;
	uint32_t size;
	int32_t  succ_ord;
	int32_t  fail_ord;
	int32_t  atype;
	uint32_t loc_id;
	uint32_t _pad;
} GenMCCmpXchgReq;

typedef struct {
	uint64_t ptr;
	uint64_t val;
	uint32_t size;
	int32_t  op;
	int32_t  ord;
	int32_t  atype;
	uint32_t loc_id;
	uint32_t wattr;
} GenMCAtomicRMWReq;

/* Matches NativeGlobalDesc / NativeFuncDesc emitted by NativeInstrumentPass */
typedef struct {
	uint64_t addr;
	uint64_t size;
	uint64_t tls_offset;
	uint64_t name_ptr;
	uint8_t  is_const;
	uint8_t  is_tls_init;
	uint8_t  is_internal;
	uint8_t  pad[5];
} GenMCGlobalDescGuest;

typedef struct {
	uint64_t addr;
	uint64_t name_ptr;
} GenMCFuncDescGuest;

#endif /* __GENMC_DETHV_PROTOCOL_H__ */
