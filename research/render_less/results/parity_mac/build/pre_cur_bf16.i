
typedef signed char __int8_t;
typedef unsigned char __uint8_t;
typedef short __int16_t;
typedef unsigned short __uint16_t;
typedef int __int32_t;
typedef unsigned int __uint32_t;
typedef long long __int64_t;
typedef unsigned long long __uint64_t;
typedef long __darwin_intptr_t;
typedef unsigned int __darwin_natural_t;
typedef int __darwin_ct_rune_t;
typedef union {
 char __mbstate8[128];
 long long _mbstateL;
} __mbstate_t;
typedef __mbstate_t __darwin_mbstate_t;
typedef long int __darwin_ptrdiff_t;
typedef long unsigned int __darwin_size_t;
typedef __builtin_va_list __darwin_va_list;
typedef int __darwin_wchar_t;
typedef __darwin_wchar_t __darwin_rune_t;
typedef int __darwin_wint_t;
typedef unsigned long __darwin_clock_t;
typedef __uint32_t __darwin_socklen_t;
typedef long __darwin_ssize_t;
typedef long __darwin_time_t;
typedef __int64_t __darwin_blkcnt_t;
typedef __int32_t __darwin_blksize_t;
typedef __int32_t __darwin_dev_t;
typedef unsigned int __darwin_fsblkcnt_t;
typedef unsigned int __darwin_fsfilcnt_t;
typedef __uint32_t __darwin_gid_t;
typedef __uint32_t __darwin_id_t;
typedef __uint64_t __darwin_ino64_t;
typedef __darwin_ino64_t __darwin_ino_t;
typedef __darwin_natural_t __darwin_mach_port_name_t;
typedef __darwin_mach_port_name_t __darwin_mach_port_t;
typedef __uint16_t __darwin_mode_t;
typedef __int64_t __darwin_off_t;
typedef __int32_t __darwin_pid_t;
typedef __uint32_t __darwin_sigset_t;
typedef __int32_t __darwin_suseconds_t;
typedef __uint32_t __darwin_uid_t;
typedef __uint32_t __darwin_useconds_t;
typedef unsigned char __darwin_uuid_t[16];
typedef char __darwin_uuid_string_t[37];
struct __darwin_pthread_handler_rec {
 void (*__routine)(void *);
 void *__arg;
 struct __darwin_pthread_handler_rec *__next;
};
struct _opaque_pthread_attr_t {
 long __sig;
 char __opaque[56];
};
struct _opaque_pthread_cond_t {
 long __sig;
 char __opaque[40];
};
struct _opaque_pthread_condattr_t {
 long __sig;
 char __opaque[8];
};
struct _opaque_pthread_mutex_t {
 long __sig;
 char __opaque[56];
};
struct _opaque_pthread_mutexattr_t {
 long __sig;
 char __opaque[8];
};
struct _opaque_pthread_once_t {
 long __sig;
 char __opaque[8];
};
struct _opaque_pthread_rwlock_t {
 long __sig;
 char __opaque[192];
};
struct _opaque_pthread_rwlockattr_t {
 long __sig;
 char __opaque[16];
};
struct _opaque_pthread_t {
 long __sig;
 struct __darwin_pthread_handler_rec *__cleanup_stack;
 char __opaque[8176];
};
typedef struct _opaque_pthread_attr_t __darwin_pthread_attr_t;
typedef struct _opaque_pthread_cond_t __darwin_pthread_cond_t;
typedef struct _opaque_pthread_condattr_t __darwin_pthread_condattr_t;
typedef unsigned long __darwin_pthread_key_t;
typedef struct _opaque_pthread_mutex_t __darwin_pthread_mutex_t;
typedef struct _opaque_pthread_mutexattr_t __darwin_pthread_mutexattr_t;
typedef struct _opaque_pthread_once_t __darwin_pthread_once_t;
typedef struct _opaque_pthread_rwlock_t __darwin_pthread_rwlock_t;
typedef struct _opaque_pthread_rwlockattr_t __darwin_pthread_rwlockattr_t;
typedef struct _opaque_pthread_t *__darwin_pthread_t;
typedef int __darwin_nl_item;
typedef int __darwin_wctrans_t;
typedef __uint32_t __darwin_wctype_t;

typedef enum {
 P_ALL,
 P_PID,
 P_PGID
} idtype_t;
typedef __darwin_pid_t pid_t;
typedef __darwin_id_t id_t;
typedef int sig_atomic_t;
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;

typedef unsigned char u_int8_t;
typedef unsigned short u_int16_t;
typedef unsigned int u_int32_t;
typedef unsigned long long u_int64_t;
typedef int64_t register_t;
typedef __darwin_intptr_t intptr_t;
typedef unsigned long uintptr_t;
typedef u_int64_t user_addr_t;
typedef u_int64_t user_size_t;
typedef int64_t user_ssize_t;
typedef int64_t user_long_t;
typedef u_int64_t user_ulong_t;
typedef int64_t user_time_t;
typedef int64_t user_off_t;
typedef u_int64_t syscall_arg_t;
struct __darwin_arm_exception_state
{
 __uint32_t __exception;
 __uint32_t __fsr;
 __uint32_t __far;
};
struct __darwin_arm_exception_state64
{
 __uint64_t __far;
 __uint32_t __esr;
 __uint32_t __exception;
};
struct __darwin_arm_exception_state64_v2
{
 __uint64_t __far;
 __uint64_t __esr;
};
struct __darwin_arm_thread_state
{
 __uint32_t __r[13];
 __uint32_t __sp;
 __uint32_t __lr;
 __uint32_t __pc;
 __uint32_t __cpsr;
};
struct __darwin_arm_thread_state64
{
 __uint64_t __x[29];
 __uint64_t __fp;
 __uint64_t __lr;
 __uint64_t __sp;
 __uint64_t __pc;
 __uint32_t __cpsr;
 __uint32_t __pad;
};
struct __darwin_arm_vfp_state
{
 __uint32_t __r[64];
 __uint32_t __fpscr;
};
struct __darwin_arm_neon_state64
{
 __uint128_t __v[32];
 __uint32_t __fpsr;
 __uint32_t __fpcr;
};
struct __darwin_arm_neon_state
{
 __uint128_t __v[16];
 __uint32_t __fpsr;
 __uint32_t __fpcr;
};
struct __arm_pagein_state
{
 int __pagein_error;
};
struct __darwin_arm_sme_state
{
 __uint64_t __svcr;
 __uint64_t __tpidr2_el0;
 __uint16_t __svl_b;
};
struct __darwin_arm_sve_z_state
{
 char __z[16][256];
} __attribute__((aligned(4)));
struct __darwin_arm_sve_p_state
{
 char __p[16][256 / 8];
} __attribute__((aligned(4)));
struct __darwin_arm_sme_za_state
{
 char __za[4096];
} __attribute__((aligned(4)));
struct __darwin_arm_sme2_state
{
 char __zt0[64];
} __attribute__((aligned(4)));
struct __arm_legacy_debug_state
{
 __uint32_t __bvr[16];
 __uint32_t __bcr[16];
 __uint32_t __wvr[16];
 __uint32_t __wcr[16];
};
struct __darwin_arm_debug_state32
{
 __uint32_t __bvr[16];
 __uint32_t __bcr[16];
 __uint32_t __wvr[16];
 __uint32_t __wcr[16];
 __uint64_t __mdscr_el1;
};
struct __darwin_arm_debug_state64
{
 __uint64_t __bvr[16];
 __uint64_t __bcr[16];
 __uint64_t __wvr[16];
 __uint64_t __wcr[16];
 __uint64_t __mdscr_el1;
};
struct __darwin_arm_cpmu_state64
{
 __uint64_t __ctrs[16];
};
struct __darwin_mcontext32
{
 struct __darwin_arm_exception_state __es;
 struct __darwin_arm_thread_state __ss;
 struct __darwin_arm_vfp_state __fs;
};
struct __darwin_mcontext64
{
 struct __darwin_arm_exception_state64 __es;
 struct __darwin_arm_thread_state64 __ss;
 struct __darwin_arm_neon_state64 __ns;
};
typedef struct __darwin_mcontext64 *mcontext_t;

typedef __darwin_pthread_attr_t pthread_attr_t;

struct __darwin_sigaltstack
{
 void *ss_sp;
 __darwin_size_t ss_size;
 int ss_flags;
};
typedef struct __darwin_sigaltstack stack_t;
struct __darwin_ucontext
{
 int uc_onstack;
 __darwin_sigset_t uc_sigmask;
 struct __darwin_sigaltstack uc_stack;
 struct __darwin_ucontext *uc_link;
 __darwin_size_t uc_mcsize;
 struct __darwin_mcontext64 *uc_mcontext;
};
typedef struct __darwin_ucontext ucontext_t;
typedef __darwin_sigset_t sigset_t;
typedef __darwin_size_t size_t;
typedef __darwin_uid_t uid_t;

union sigval {
 int sival_int;
 void *sival_ptr;
};
struct sigevent {
 int sigev_notify;
 int sigev_signo;
 union sigval sigev_value;
 void (*sigev_notify_function)(union sigval);
 pthread_attr_t *sigev_notify_attributes;
};
typedef struct __siginfo {
 int si_signo;
 int si_errno;
 int si_code;
 pid_t si_pid;
 uid_t si_uid;
 int si_status;
 void *si_addr;
 union sigval si_value;
 long si_band;
 unsigned long __pad[7];
} siginfo_t;
union __sigaction_u {
 void (*__sa_handler)(int);
 void (*__sa_sigaction)(int, struct __siginfo *,
     void *);
};
struct __sigaction {
 union __sigaction_u __sigaction_u;
 void (*sa_tramp)(void *, int, int, siginfo_t *, void *);
 sigset_t sa_mask;
 int sa_flags;
};
struct sigaction {
 union __sigaction_u __sigaction_u;
 sigset_t sa_mask;
 int sa_flags;
};
typedef void (*sig_t)(int);
struct sigvec {
 void (*sv_handler)(int);
 int sv_mask;
 int sv_flags;
};
struct sigstack {
 char *ss_sp;
 int ss_onstack;
};
void(*signal(int, void (*)(int)))(int);
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int8_t int_least8_t;
typedef int16_t int_least16_t;
typedef int32_t int_least32_t;
typedef int64_t int_least64_t;
typedef uint8_t uint_least8_t;
typedef uint16_t uint_least16_t;
typedef uint32_t uint_least32_t;
typedef uint64_t uint_least64_t;
typedef int8_t int_fast8_t;
typedef int16_t int_fast16_t;
typedef int32_t int_fast32_t;
typedef int64_t int_fast64_t;
typedef uint8_t uint_fast8_t;
typedef uint16_t uint_fast16_t;
typedef uint32_t uint_fast32_t;
typedef uint64_t uint_fast64_t;
typedef long int intmax_t;
typedef long unsigned int uintmax_t;
struct timeval
{
 __darwin_time_t tv_sec;
 __darwin_suseconds_t tv_usec;
};
typedef __uint64_t rlim_t;
struct rusage {
 struct timeval ru_utime;
 struct timeval ru_stime;
 long ru_maxrss;
 long ru_ixrss;
 long ru_idrss;
 long ru_isrss;
 long ru_minflt;
 long ru_majflt;
 long ru_nswap;
 long ru_inblock;
 long ru_oublock;
 long ru_msgsnd;
 long ru_msgrcv;
 long ru_nsignals;
 long ru_nvcsw;
 long ru_nivcsw;
};
typedef void *rusage_info_t;
struct rusage_info_v0 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
};
struct rusage_info_v1 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
 uint64_t ri_child_user_time;
 uint64_t ri_child_system_time;
 uint64_t ri_child_pkg_idle_wkups;
 uint64_t ri_child_interrupt_wkups;
 uint64_t ri_child_pageins;
 uint64_t ri_child_elapsed_abstime;
};
struct rusage_info_v2 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
 uint64_t ri_child_user_time;
 uint64_t ri_child_system_time;
 uint64_t ri_child_pkg_idle_wkups;
 uint64_t ri_child_interrupt_wkups;
 uint64_t ri_child_pageins;
 uint64_t ri_child_elapsed_abstime;
 uint64_t ri_diskio_bytesread;
 uint64_t ri_diskio_byteswritten;
};
struct rusage_info_v3 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
 uint64_t ri_child_user_time;
 uint64_t ri_child_system_time;
 uint64_t ri_child_pkg_idle_wkups;
 uint64_t ri_child_interrupt_wkups;
 uint64_t ri_child_pageins;
 uint64_t ri_child_elapsed_abstime;
 uint64_t ri_diskio_bytesread;
 uint64_t ri_diskio_byteswritten;
 uint64_t ri_cpu_time_qos_default;
 uint64_t ri_cpu_time_qos_maintenance;
 uint64_t ri_cpu_time_qos_background;
 uint64_t ri_cpu_time_qos_utility;
 uint64_t ri_cpu_time_qos_legacy;
 uint64_t ri_cpu_time_qos_user_initiated;
 uint64_t ri_cpu_time_qos_user_interactive;
 uint64_t ri_billed_system_time;
 uint64_t ri_serviced_system_time;
};
struct rusage_info_v4 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
 uint64_t ri_child_user_time;
 uint64_t ri_child_system_time;
 uint64_t ri_child_pkg_idle_wkups;
 uint64_t ri_child_interrupt_wkups;
 uint64_t ri_child_pageins;
 uint64_t ri_child_elapsed_abstime;
 uint64_t ri_diskio_bytesread;
 uint64_t ri_diskio_byteswritten;
 uint64_t ri_cpu_time_qos_default;
 uint64_t ri_cpu_time_qos_maintenance;
 uint64_t ri_cpu_time_qos_background;
 uint64_t ri_cpu_time_qos_utility;
 uint64_t ri_cpu_time_qos_legacy;
 uint64_t ri_cpu_time_qos_user_initiated;
 uint64_t ri_cpu_time_qos_user_interactive;
 uint64_t ri_billed_system_time;
 uint64_t ri_serviced_system_time;
 uint64_t ri_logical_writes;
 uint64_t ri_lifetime_max_phys_footprint;
 uint64_t ri_instructions;
 uint64_t ri_cycles;
 uint64_t ri_billed_energy;
 uint64_t ri_serviced_energy;
 uint64_t ri_interval_max_phys_footprint;
 uint64_t ri_runnable_time;
};
struct rusage_info_v5 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
 uint64_t ri_child_user_time;
 uint64_t ri_child_system_time;
 uint64_t ri_child_pkg_idle_wkups;
 uint64_t ri_child_interrupt_wkups;
 uint64_t ri_child_pageins;
 uint64_t ri_child_elapsed_abstime;
 uint64_t ri_diskio_bytesread;
 uint64_t ri_diskio_byteswritten;
 uint64_t ri_cpu_time_qos_default;
 uint64_t ri_cpu_time_qos_maintenance;
 uint64_t ri_cpu_time_qos_background;
 uint64_t ri_cpu_time_qos_utility;
 uint64_t ri_cpu_time_qos_legacy;
 uint64_t ri_cpu_time_qos_user_initiated;
 uint64_t ri_cpu_time_qos_user_interactive;
 uint64_t ri_billed_system_time;
 uint64_t ri_serviced_system_time;
 uint64_t ri_logical_writes;
 uint64_t ri_lifetime_max_phys_footprint;
 uint64_t ri_instructions;
 uint64_t ri_cycles;
 uint64_t ri_billed_energy;
 uint64_t ri_serviced_energy;
 uint64_t ri_interval_max_phys_footprint;
 uint64_t ri_runnable_time;
 uint64_t ri_flags;
};
struct rusage_info_v6 {
 uint8_t ri_uuid[16];
 uint64_t ri_user_time;
 uint64_t ri_system_time;
 uint64_t ri_pkg_idle_wkups;
 uint64_t ri_interrupt_wkups;
 uint64_t ri_pageins;
 uint64_t ri_wired_size;
 uint64_t ri_resident_size;
 uint64_t ri_phys_footprint;
 uint64_t ri_proc_start_abstime;
 uint64_t ri_proc_exit_abstime;
 uint64_t ri_child_user_time;
 uint64_t ri_child_system_time;
 uint64_t ri_child_pkg_idle_wkups;
 uint64_t ri_child_interrupt_wkups;
 uint64_t ri_child_pageins;
 uint64_t ri_child_elapsed_abstime;
 uint64_t ri_diskio_bytesread;
 uint64_t ri_diskio_byteswritten;
 uint64_t ri_cpu_time_qos_default;
 uint64_t ri_cpu_time_qos_maintenance;
 uint64_t ri_cpu_time_qos_background;
 uint64_t ri_cpu_time_qos_utility;
 uint64_t ri_cpu_time_qos_legacy;
 uint64_t ri_cpu_time_qos_user_initiated;
 uint64_t ri_cpu_time_qos_user_interactive;
 uint64_t ri_billed_system_time;
 uint64_t ri_serviced_system_time;
 uint64_t ri_logical_writes;
 uint64_t ri_lifetime_max_phys_footprint;
 uint64_t ri_instructions;
 uint64_t ri_cycles;
 uint64_t ri_billed_energy;
 uint64_t ri_serviced_energy;
 uint64_t ri_interval_max_phys_footprint;
 uint64_t ri_runnable_time;
 uint64_t ri_flags;
 uint64_t ri_user_ptime;
 uint64_t ri_system_ptime;
 uint64_t ri_pinstructions;
 uint64_t ri_pcycles;
 uint64_t ri_energy_nj;
 uint64_t ri_penergy_nj;
 uint64_t ri_secure_time_in_system;
 uint64_t ri_secure_ptime_in_system;
 uint64_t ri_neural_footprint;
 uint64_t ri_lifetime_max_neural_footprint;
 uint64_t ri_interval_max_neural_footprint;
 uint64_t ri_conclave_footprint;
 uint64_t ri_page_wait_time_mach;
 uint64_t ri_page_cache_hits;
 uint64_t ri_reserved[6];
};
typedef struct rusage_info_v6 rusage_info_current;
struct rlimit {
 rlim_t rlim_cur;
 rlim_t rlim_max;
};
struct proc_rlimit_control_wakeupmon {
 uint32_t wm_flags;
 int32_t wm_rate;
};
int getpriority(int, id_t);
int getiopolicy_np(int, int) __attribute__((availability(macosx,introduced=10.5)));
int getrlimit(int, struct rlimit *) __asm("_" "getrlimit" );
int getrusage(int, struct rusage *);
int setpriority(int, id_t, int);
int setiopolicy_np(int, int, int) __attribute__((availability(macosx,introduced=10.5)));
int setrlimit(int, const struct rlimit *) __asm("_" "setrlimit" );
static inline
__uint16_t
_OSSwapInt16(
 __uint16_t _data
 )
{
 return (__uint16_t)(_data << 8 | _data >> 8);
}
static inline
__uint32_t
_OSSwapInt32(
 __uint32_t _data
 )
{
 _data = __builtin_bswap32(_data);
 return _data;
}
static inline
__uint64_t
_OSSwapInt64(
 __uint64_t _data
 )
{
 return __builtin_bswap64(_data);
}
union wait {
 int w_status;
 struct {
  unsigned int w_Termsig:7,
      w_Coredump:1,
      w_Retcode:8,
      w_Filler:16;
 } w_T;
 struct {
  unsigned int w_Stopval:8,
      w_Stopsig:8,
      w_Filler:16;
 } w_S;
};
pid_t wait(int *) __asm("_" "wait" );
pid_t waitpid(pid_t, int *, int) __asm("_" "waitpid" );
int waitid(idtype_t, id_t, siginfo_t *, int) __asm("_" "waitid" );
pid_t wait3(int *, int, struct rusage *);
pid_t wait4(pid_t, int *, int, struct rusage *);

void * alloca(size_t __size);
typedef __darwin_ct_rune_t ct_rune_t;
typedef __darwin_rune_t rune_t;
typedef __darwin_wchar_t wchar_t;
typedef struct {
 int quot;
 int rem;
} div_t;
typedef struct {
 long quot;
 long rem;
} ldiv_t;
typedef struct {
 long long quot;
 long long rem;
} lldiv_t;
extern int __mb_cur_max;
typedef unsigned long long malloc_type_id_t;
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_malloc(size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(1)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_calloc(size_t count, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(1,2)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void malloc_type_free(void * ptr, malloc_type_id_t type_id);
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_realloc(void * ptr, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(2)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_valloc(size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(1)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_aligned_alloc(size_t alignment, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_align(1))) __attribute__((alloc_size(2)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
int malloc_type_posix_memalign(void * *memptr, size_t alignment, size_t size, malloc_type_id_t type_id) ;
typedef struct _malloc_zone_t malloc_zone_t;
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_zone_malloc(malloc_zone_t *zone, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(2)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_zone_calloc(malloc_zone_t *zone, size_t count, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(2,3)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void malloc_type_zone_free(malloc_zone_t *zone, void * ptr, malloc_type_id_t type_id);
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_zone_realloc(malloc_zone_t *zone, void * ptr, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(3)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_zone_valloc(malloc_zone_t *zone, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(2)));
__attribute__((availability(macos,introduced=14.0))) __attribute__((availability(ios,introduced=17.0))) __attribute__((availability(tvos,introduced=17.0))) __attribute__((availability(watchos,introduced=10.0))) __attribute__((availability(visionos,introduced=1.0))) __attribute__((availability(driverkit,introduced=23.0)))
void * malloc_type_zone_memalign(malloc_zone_t *zone, size_t alignment, size_t size, malloc_type_id_t type_id) __attribute__((__warn_unused_result__)) __attribute__((alloc_align(2))) __attribute__((alloc_size(3)));
void * malloc(size_t __size) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(1))) ;
void * calloc(size_t __count, size_t __size) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(1,2))) ;
void free(void * );
void * realloc(void * __ptr, size_t __size) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(2))) ;
void * reallocf(void * __ptr, size_t __size) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(2)));
void * valloc(size_t __size) __attribute__((__warn_unused_result__)) __attribute__((alloc_size(1))) ;
void * aligned_alloc(size_t __alignment, size_t __size) __attribute__((__warn_unused_result__)) __attribute__((alloc_align(1))) __attribute__((alloc_size(2))) __attribute__((availability(macosx,introduced=10.15))) __attribute__((availability(ios,introduced=13.0))) __attribute__((availability(tvos,introduced=13.0))) __attribute__((availability(watchos,introduced=6.0)));
int posix_memalign(void * *__memptr, size_t __alignment, size_t __size) __attribute__((availability(macosx,introduced=10.6)));
void abort(void) __attribute__((__cold__)) __attribute__((__noreturn__));
int abs(int) __attribute__((__const__));
int atexit(void (* _Nonnull)(void));
int at_quick_exit(void (*)(void));
double atof(const char *);
int atoi(const char *);
long atol(const char *);
long long
  atoll(const char *);
void *bsearch(const void *__key, const void * __base, size_t __nel,
     size_t __width, int (* _Nonnull __compar)(const void *, const void *));
div_t div(int, int) __attribute__((__const__));
void exit(int) __attribute__((__noreturn__));
char * getenv(const char *);
long labs(long) __attribute__((__const__));
ldiv_t ldiv(long, long) __attribute__((__const__));
long long
  llabs(long long);
lldiv_t lldiv(long long, long long);
int mblen(const char * __s, size_t __n);
size_t mbstowcs(wchar_t * restrict , const char * restrict, size_t __n);
int mbtowc(wchar_t * restrict, const char * restrict , size_t __n);
void qsort(void * __base, size_t __nel, size_t __width,
     int (* _Nonnull __compar)(const void *, const void *));
void quick_exit(int) __attribute__((__noreturn__));
int rand(void) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
void srand(unsigned) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
double strtod(const char *, char * *) __asm("_" "strtod" );
float strtof(const char *, char * *) __asm("_" "strtof" );
long strtol(const char *__str, char * *__endptr, int __base);
long double
  strtold(const char *, char * *);
long long
  strtoll(const char *__str, char * *__endptr, int __base);
unsigned long
  strtoul(const char *__str, char * *__endptr, int __base);
unsigned long long
  strtoull(const char *__str, char * *__endptr, int __base);
__attribute__((__availability__(swift, unavailable, message="Use posix_spawn APIs or NSTask instead. (On iOS, process spawning is unavailable.)")))
__attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,unavailable)))
__attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)))
int system(const char *) __asm("_" "system" );
size_t wcstombs(char * restrict , const wchar_t * restrict, size_t __n);
int wctomb(char *, wchar_t);
void _Exit(int) __attribute__((__noreturn__));
long a64l(const char *);
double drand48(void);
char * ecvt(double, int, int *restrict, int *restrict);
double erand48(unsigned short[3]);
char * fcvt(double, int, int *restrict, int *restrict);
char * gcvt(double, int, char *) ;
int getsubopt(char * *, char * const *, char * *);
int grantpt(int);
char *
  initstate(unsigned, char *, size_t __size);
long jrand48(unsigned short[3]) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
char *l64a(long);
void lcong48(unsigned short[7]);
long lrand48(void) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
__attribute__((__deprecated__("This function is provided for compatibility reasons only.  Due to security concerns inherent in the design of mktemp(3), it is highly recommended that you use mkstemp(3) instead.")))
char * mktemp(char *);
int mkstemp(char *);
long mrand48(void) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
long nrand48(unsigned short[3]) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
int posix_openpt(int);
char * ptsname(int);
int ptsname_r(int fildes, char * buffer, size_t buflen) __attribute__((availability(macos,introduced=10.13.4))) __attribute__((availability(ios,introduced=11.3))) __attribute__((availability(tvos,introduced=11.3))) __attribute__((availability(watchos,introduced=4.3)));
int putenv(char *) __asm("_" "putenv" );
long random(void) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
int rand_r(unsigned *) __attribute__((__availability__(swift, unavailable, message="Use arc4random instead.")));
char * realpath(const char * restrict, char * restrict ) __asm("_" "realpath" "$DARWIN_EXTSN");
unsigned short * seed48(unsigned short[3]);
int setenv(const char * __name, const char * __value, int __overwrite) __asm("_" "setenv" );
void setkey(const char *) __asm("_" "setkey" );
char * setstate(const char *);
void srand48(long);
void srandom(unsigned);
int unlockpt(int);
int unsetenv(const char *) __asm("_" "unsetenv" );
typedef __darwin_dev_t dev_t;
typedef __darwin_mode_t mode_t;
uint32_t arc4random(void);
void arc4random_addrandom(unsigned char * , int __datlen)
    __attribute__((availability(macosx,introduced=10.0))) __attribute__((availability(macosx,deprecated=10.12,message="use arc4random_stir")))
    __attribute__((availability(ios,introduced=2.0))) __attribute__((availability(ios,deprecated=10.0,message="use arc4random_stir")))
    __attribute__((availability(tvos,introduced=2.0))) __attribute__((availability(tvos,deprecated=10.0,message="use arc4random_stir")))
    __attribute__((availability(watchos,introduced=1.0))) __attribute__((availability(watchos,deprecated=3.0,message="use arc4random_stir")));
void arc4random_buf(void * __buf, size_t __nbytes) __attribute__((availability(macosx,introduced=10.7)));
void arc4random_stir(void);
uint32_t
  arc4random_uniform(uint32_t __upper_bound) __attribute__((availability(macosx,introduced=10.7)));
int atexit_b(void (^ _Nonnull)(void)) __attribute__((availability(macosx,introduced=10.6)));
void *bsearch_b(const void *__key, const void * __base, size_t __nel,
     size_t __width, int (^ _Nonnull __compar)(const void *, const void *) __attribute__((__noescape__)))
     __attribute__((availability(macosx,introduced=10.6)));
char * cgetcap(char *, const char *, int);
int cgetclose(void);
int cgetent(char * *, char * *, const char *);
int cgetfirst(char * *, char * *);
int cgetmatch(const char *, const char *);
int cgetnext(char * *, char * *);
int cgetnum(char *, const char *, long *);
int cgetset(const char *);
int cgetstr(char *, const char *, char * *);
int cgetustr(char *, const char *, char * *);
int daemon(int, int) __asm("_" "daemon" ) __attribute__((availability(macosx,introduced=10.0,deprecated=10.5,message="Use posix_spawn APIs instead."))) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
char * devname(dev_t, mode_t);
char * devname_r(dev_t, mode_t, char * buf, int len);
char * getbsize(int *, long *);
int getloadavg(double [], int __nelem);
const char
 *getprogname(void);
void setprogname(const char *);
int heapsort(void * __base, size_t __nel, size_t __width,
     int (* _Nonnull __compar)(const void *, const void *));
int heapsort_b(void * __base, size_t __nel, size_t __width,
     int (^ _Nonnull __compar)(const void *, const void *) __attribute__((__noescape__)))
     __attribute__((availability(macosx,introduced=10.6)));
int mergesort(void * __base, size_t __nel, size_t __width,
     int (* _Nonnull __compar)(const void *, const void *));
int mergesort_b(void * __base, size_t __nel, size_t __width,
     int (^ _Nonnull __compar)(const void *, const void *) __attribute__((__noescape__)))
     __attribute__((availability(macosx,introduced=10.6)));
void psort(void * __base, size_t __nel, size_t __width,
     int (* _Nonnull __compar)(const void *, const void *))
     __attribute__((availability(macosx,introduced=10.6)));
void psort_b(void * __base, size_t __nel, size_t __width,
     int (^ _Nonnull __compar)(const void *, const void *) __attribute__((__noescape__)))
     __attribute__((availability(macosx,introduced=10.6)));
void psort_r(void * __base, size_t __nel, size_t __width, void *,
     int (* _Nonnull __compar)(void *, const void *, const void *))
     __attribute__((availability(macosx,introduced=10.6)));
void qsort_b(void * __base, size_t __nel, size_t __width,
     int (^ _Nonnull __compar)(const void *, const void *) __attribute__((__noescape__)))
     __attribute__((availability(macosx,introduced=10.6)));
void qsort_r(void * __base, size_t __nel, size_t __width, void *,
     int (* _Nonnull __compar)(void *, const void *, const void *));
int radixsort(const unsigned char * * __base, int __nel, const unsigned char * __table,
     unsigned __endbyte);
int rpmatch(const char *)
 __attribute__((availability(macos,introduced=10.15))) __attribute__((availability(ios,introduced=13.0))) __attribute__((availability(tvos,introduced=13.0))) __attribute__((availability(watchos,introduced=6.0)));
int sradixsort(const unsigned char * * __base, int __nel, const unsigned char * __table,
     unsigned __endbyte);
void sranddev(void);
void srandomdev(void);
long long
 strtonum(const char *__numstr, long long __minval, long long __maxval, const char * *__errstrp)
 __attribute__((availability(macos,introduced=11.0))) __attribute__((availability(ios,introduced=14.0))) __attribute__((availability(tvos,introduced=14.0))) __attribute__((availability(watchos,introduced=7.0)));
long long
  strtoq(const char *__str, char * *__endptr, int __base);
unsigned long long
  strtouq(const char *__str, char * *__endptr, int __base);
extern char * suboptarg;
 typedef float float_t;
    typedef double double_t;
extern int __math_errhandling(void);
extern int __fpclassifyf(float);
extern int __fpclassifyd(double);
extern int __fpclassifyl(long double);
inline __attribute__ ((__always_inline__)) int __inline_isfinitef(float);
inline __attribute__ ((__always_inline__)) int __inline_isfinited(double);
inline __attribute__ ((__always_inline__)) int __inline_isfinitel(long double);
inline __attribute__ ((__always_inline__)) int __inline_isinff(float);
inline __attribute__ ((__always_inline__)) int __inline_isinfd(double);
inline __attribute__ ((__always_inline__)) int __inline_isinfl(long double);
inline __attribute__ ((__always_inline__)) int __inline_isnanf(float);
inline __attribute__ ((__always_inline__)) int __inline_isnand(double);
inline __attribute__ ((__always_inline__)) int __inline_isnanl(long double);
inline __attribute__ ((__always_inline__)) int __inline_isnormalf(float);
inline __attribute__ ((__always_inline__)) int __inline_isnormald(double);
inline __attribute__ ((__always_inline__)) int __inline_isnormall(long double);
inline __attribute__ ((__always_inline__)) int __inline_signbitf(float);
inline __attribute__ ((__always_inline__)) int __inline_signbitd(double);
inline __attribute__ ((__always_inline__)) int __inline_signbitl(long double);
inline __attribute__ ((__always_inline__)) int __inline_isfinitef(float __x) {
    return __x == __x && __builtin_fabsf(__x) != __builtin_inff();
}
inline __attribute__ ((__always_inline__)) int __inline_isfinited(double __x) {
    return __x == __x && __builtin_fabs(__x) != __builtin_inf();
}
inline __attribute__ ((__always_inline__)) int __inline_isfinitel(long double __x) {
    return __x == __x && __builtin_fabsl(__x) != __builtin_infl();
}
inline __attribute__ ((__always_inline__)) int __inline_isinff(float __x) {
    return __builtin_fabsf(__x) == __builtin_inff();
}
inline __attribute__ ((__always_inline__)) int __inline_isinfd(double __x) {
    return __builtin_fabs(__x) == __builtin_inf();
}
inline __attribute__ ((__always_inline__)) int __inline_isinfl(long double __x) {
    return __builtin_fabsl(__x) == __builtin_infl();
}
inline __attribute__ ((__always_inline__)) int __inline_isnanf(float __x) {
    return __x != __x;
}
inline __attribute__ ((__always_inline__)) int __inline_isnand(double __x) {
    return __x != __x;
}
inline __attribute__ ((__always_inline__)) int __inline_isnanl(long double __x) {
    return __x != __x;
}
inline __attribute__ ((__always_inline__)) int __inline_signbitf(float __x) {
    union { float __f; unsigned int __u; } __u;
    __u.__f = __x;
    return (int)(__u.__u >> 31);
}
inline __attribute__ ((__always_inline__)) int __inline_signbitd(double __x) {
    union { double __f; unsigned long long __u; } __u;
    __u.__f = __x;
    return (int)(__u.__u >> 63);
}
inline __attribute__ ((__always_inline__)) int __inline_signbitl(long double __x) {
    union { long double __f; unsigned long long __u;} __u;
    __u.__f = __x;
    return (int)(__u.__u >> 63);
}
inline __attribute__ ((__always_inline__)) int __inline_isnormalf(float __x) {
    return __inline_isfinitef(__x) && __builtin_fabsf(__x) >= 1.17549435e-38F;
}
inline __attribute__ ((__always_inline__)) int __inline_isnormald(double __x) {
    return __inline_isfinited(__x) && __builtin_fabs(__x) >= 2.2250738585072014e-308;
}
inline __attribute__ ((__always_inline__)) int __inline_isnormall(long double __x) {
    return __inline_isfinitel(__x) && __builtin_fabsl(__x) >= 2.2250738585072014e-308L;
}
extern float acosf(float);
extern double acos(double);
extern long double acosl(long double);
extern float asinf(float);
extern double asin(double);
extern long double asinl(long double);
extern float atanf(float);
extern double atan(double);
extern long double atanl(long double);
extern float atan2f(float, float);
extern double atan2(double, double);
extern long double atan2l(long double, long double);
extern float cosf(float);
extern double cos(double);
extern long double cosl(long double);
extern float sinf(float);
extern double sin(double);
extern long double sinl(long double);
extern float tanf(float);
extern double tan(double);
extern long double tanl(long double);
extern float acoshf(float);
extern double acosh(double);
extern long double acoshl(long double);
extern float asinhf(float);
extern double asinh(double);
extern long double asinhl(long double);
extern float atanhf(float);
extern double atanh(double);
extern long double atanhl(long double);
extern float coshf(float);
extern double cosh(double);
extern long double coshl(long double);
extern float sinhf(float);
extern double sinh(double);
extern long double sinhl(long double);
extern float tanhf(float);
extern double tanh(double);
extern long double tanhl(long double);
extern float expf(float);
extern double exp(double);
extern long double expl(long double);
extern float exp2f(float);
extern double exp2(double);
extern long double exp2l(long double);
extern float expm1f(float);
extern double expm1(double);
extern long double expm1l(long double);
extern float logf(float);
extern double log(double);
extern long double logl(long double);
extern float log10f(float);
extern double log10(double);
extern long double log10l(long double);
extern float log2f(float);
extern double log2(double);
extern long double log2l(long double);
extern float log1pf(float);
extern double log1p(double);
extern long double log1pl(long double);
extern float logbf(float);
extern double logb(double);
extern long double logbl(long double);
extern float modff(float, float *);
extern double modf(double, double *);
extern long double modfl(long double, long double *);
extern float ldexpf(float, int);
extern double ldexp(double, int);
extern long double ldexpl(long double, int);
extern float frexpf(float, int *);
extern double frexp(double, int *);
extern long double frexpl(long double, int *);
extern int ilogbf(float);
extern int ilogb(double);
extern int ilogbl(long double);
extern float scalbnf(float, int);
extern double scalbn(double, int);
extern long double scalbnl(long double, int);
extern float scalblnf(float, long int);
extern double scalbln(double, long int);
extern long double scalblnl(long double, long int);
extern float fabsf(float);
extern double fabs(double);
extern long double fabsl(long double);
extern float cbrtf(float);
extern double cbrt(double);
extern long double cbrtl(long double);
extern float hypotf(float, float);
extern double hypot(double, double);
extern long double hypotl(long double, long double);
extern float powf(float, float);
extern double pow(double, double);
extern long double powl(long double, long double);
extern float sqrtf(float);
extern double sqrt(double);
extern long double sqrtl(long double);
extern float erff(float);
extern double erf(double);
extern long double erfl(long double);
extern float erfcf(float);
extern double erfc(double);
extern long double erfcl(long double);
extern float lgammaf(float);
extern double lgamma(double);
extern long double lgammal(long double);
extern float tgammaf(float);
extern double tgamma(double);
extern long double tgammal(long double);
extern float ceilf(float);
extern double ceil(double);
extern long double ceill(long double);
extern float floorf(float);
extern double floor(double);
extern long double floorl(long double);
extern float nearbyintf(float);
extern double nearbyint(double);
extern long double nearbyintl(long double);
extern float rintf(float);
extern double rint(double);
extern long double rintl(long double);
extern long int lrintf(float);
extern long int lrint(double);
extern long int lrintl(long double);
extern float roundf(float);
extern double round(double);
extern long double roundl(long double);
extern long int lroundf(float);
extern long int lround(double);
extern long int lroundl(long double);
extern long long int llrintf(float);
extern long long int llrint(double);
extern long long int llrintl(long double);
extern long long int llroundf(float);
extern long long int llround(double);
extern long long int llroundl(long double);
extern float truncf(float);
extern double trunc(double);
extern long double truncl(long double);
extern float fmodf(float, float);
extern double fmod(double, double);
extern long double fmodl(long double, long double);
extern float remainderf(float, float);
extern double remainder(double, double);
extern long double remainderl(long double, long double);
extern float remquof(float, float, int *);
extern double remquo(double, double, int *);
extern long double remquol(long double, long double, int *);
extern float copysignf(float, float);
extern double copysign(double, double);
extern long double copysignl(long double, long double);
extern float nanf(const char *);
extern double nan(const char *);
extern long double nanl(const char *);
extern float nextafterf(float, float);
extern double nextafter(double, double);
extern long double nextafterl(long double, long double);
extern double nexttoward(double, long double);
extern float nexttowardf(float, long double);
extern long double nexttowardl(long double, long double);
extern float fdimf(float, float);
extern double fdim(double, double);
extern long double fdiml(long double, long double);
extern float fmaxf(float, float);
extern double fmax(double, double);
extern long double fmaxl(long double, long double);
extern float fminf(float, float);
extern double fmin(double, double);
extern long double fminl(long double, long double);
extern float fmaf(float, float, float);
extern double fma(double, double, double);
extern long double fmal(long double, long double, long double);
extern float __exp10f(float) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern double __exp10(double) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
inline __attribute__ ((__always_inline__)) void __sincosf(float __x, float *__sinp, float *__cosp);
inline __attribute__ ((__always_inline__)) void __sincos(double __x, double *__sinp, double *__cosp);
extern float __cospif(float) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern double __cospi(double) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern float __sinpif(float) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern double __sinpi(double) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern float __tanpif(float) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern double __tanpi(double) __attribute__((availability(macos,introduced=10.9))) __attribute__((availability(ios,introduced=7.0)));
extern _Float16 __fabsf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __hypotf16(_Float16, _Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __sqrtf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __ceilf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __floorf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __rintf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __roundf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __truncf16(_Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __copysignf16(_Float16, _Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __nextafterf16(_Float16, _Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __fmaxf16(_Float16, _Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __fminf16(_Float16, _Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
extern _Float16 __fmaf16(_Float16, _Float16, _Float16) __attribute__((availability(macos,introduced=15.0))) __attribute__((availability(ios,introduced=18.0))) __attribute__((availability(watchos,introduced=11.0))) __attribute__((availability(tvos,introduced=18.0)));
inline __attribute__ ((__always_inline__)) void __sincospif(float __x, float *__sinp, float *__cosp);
inline __attribute__ ((__always_inline__)) void __sincospi(double __x, double *__sinp, double *__cosp);
struct __float2 { float __sinval; float __cosval; };
struct __double2 { double __sinval; double __cosval; };
extern struct __float2 __sincosf_stret(float);
extern struct __double2 __sincos_stret(double);
extern struct __float2 __sincospif_stret(float);
extern struct __double2 __sincospi_stret(double);
inline __attribute__ ((__always_inline__)) void __sincosf(float __x, float *__sinp, float *__cosp) {
    const struct __float2 __stret = __sincosf_stret(__x);
    *__sinp = __stret.__sinval; *__cosp = __stret.__cosval;
}
inline __attribute__ ((__always_inline__)) void __sincos(double __x, double *__sinp, double *__cosp) {
    const struct __double2 __stret = __sincos_stret(__x);
    *__sinp = __stret.__sinval; *__cosp = __stret.__cosval;
}
inline __attribute__ ((__always_inline__)) void __sincospif(float __x, float *__sinp, float *__cosp) {
    const struct __float2 __stret = __sincospif_stret(__x);
    *__sinp = __stret.__sinval; *__cosp = __stret.__cosval;
}
inline __attribute__ ((__always_inline__)) void __sincospi(double __x, double *__sinp, double *__cosp) {
    const struct __double2 __stret = __sincospi_stret(__x);
    *__sinp = __stret.__sinval; *__cosp = __stret.__cosval;
}
extern double j0(double) __attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,introduced=3.2)));
extern double j1(double) __attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,introduced=3.2)));
extern double jn(int, double) __attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,introduced=3.2)));
extern double y0(double) __attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,introduced=3.2)));
extern double y1(double) __attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,introduced=3.2)));
extern double yn(int, double) __attribute__((availability(macos,introduced=10.0))) __attribute__((availability(ios,introduced=3.2)));
extern double scalb(double, double);
extern int signgam;
struct exception {
    int type;
    char *name;
    double arg1;
    double arg2;
    double retval;
};
void __assert_rtn(const char *, const char *, int, const char *) __attribute__((__noreturn__)) __attribute__((__cold__)) __attribute__((__disable_tail_calls__));
struct accessx_descriptor {
 unsigned int ad_name_offset;
 int ad_flags;
 int ad_pad[2];
};
typedef __darwin_ssize_t ssize_t;
int getattrlistbulk(int, void *, void *, size_t, uint64_t) __attribute__((availability(macosx,introduced=10.10)));
int getattrlistat(int, const char *, void *, void *, size_t, unsigned long) __attribute__((availability(macosx,introduced=10.10)));
int setattrlistat(int, const char *, void *, void *, size_t, uint32_t) __attribute__((availability(macosx,introduced=10.13))) __attribute__((availability(ios,introduced=11.0))) __attribute__((availability(tvos,introduced=11.0))) __attribute__((availability(watchos,introduced=4.0)));
ssize_t freadlink(int, char * restrict, size_t) __attribute__((availability(macos,introduced=13.0))) __attribute__((availability(ios,introduced=16.0))) __attribute__((availability(tvos,introduced=16.0))) __attribute__((availability(watchos,introduced=9.0)));
typedef __darwin_gid_t gid_t;
int faccessat(int, const char *, int, int) __attribute__((availability(macosx,introduced=10.10)));
int fchownat(int, const char *, uid_t, gid_t, int) __attribute__((availability(macosx,introduced=10.10)));
int linkat(int, const char *, int, const char *, int) __attribute__((availability(macosx,introduced=10.10)));
ssize_t readlinkat(int, const char *, char *, size_t) __attribute__((availability(macosx,introduced=10.10)));
int symlinkat(const char *, int, const char *) __attribute__((availability(macosx,introduced=10.10)));
int unlinkat(int, const char *, int) __attribute__((availability(macosx,introduced=10.10)));
__attribute__((availability(macos,introduced=27.0))) __attribute__((availability(ios,introduced=27.0))) __attribute__((availability(tvos,introduced=27.0))) __attribute__((availability(watchos,introduced=27.0))) __attribute__((availability(visionos,introduced=27.0)))
int dup3(int, int, int);
__attribute__((availability(macos,introduced=27.0))) __attribute__((availability(ios,introduced=27.0))) __attribute__((availability(tvos,introduced=27.0))) __attribute__((availability(watchos,introduced=27.0))) __attribute__((availability(visionos,introduced=27.0)))
int pipe2(int [2], int);
typedef __darwin_off_t off_t;
typedef __darwin_useconds_t useconds_t;
void _exit(int) __attribute__((__noreturn__));
int access(const char *, int);
unsigned int
  alarm(unsigned int);
int chdir(const char *);
int chown(const char *, uid_t, gid_t);
int close(int) __asm("_" "close" );
int dup(int);
int dup2(int, int);
int execl(const char * __path, const char * __arg0, ...) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int execle(const char * __path, const char * __arg0, ...) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int execlp(const char * __file, const char * __arg0, ...) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int execv(const char * __path, char * const * __argv) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int execve(const char * __file, char * const * __argv, char * const * __envp) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int execvp(const char * __file, char * const * __argv) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
pid_t fork(void) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
long fpathconf(int, int);
char * getcwd(char *, size_t __size);
gid_t getegid(void);
uid_t geteuid(void);
gid_t getgid(void);
int getgroups(int __gidsetsize, gid_t []);
char * getlogin(void);
pid_t getpgrp(void);
pid_t getpid(void);
pid_t getppid(void);
uid_t getuid(void);
int isatty(int);
int link(const char *, const char *);
off_t lseek(int, off_t, int);
long pathconf(const char *, int);
int pause(void) __asm("_" "pause" );
int pipe(int [2]);
ssize_t read(int, void *, size_t __nbyte) __asm("_" "read" );
int rmdir(const char *);
int setgid(gid_t);
int setpgid(pid_t, pid_t);
pid_t setsid(void);
int setuid(uid_t);
unsigned int
  sleep(unsigned int) __asm("_" "sleep" );
long sysconf(int);
pid_t tcgetpgrp(int);
int tcsetpgrp(int, pid_t);
char * ttyname(int);
int ttyname_r(int, char *, size_t __len) __asm("_" "ttyname_r" );
int unlink(const char *);
ssize_t write(int __fd, const void * __buf, size_t __nbyte) __asm("_" "write" );
size_t confstr(int, char *, size_t __len) __asm("_" "confstr" );
int getopt(int __argc, char * const [], const char *) __asm("_" "getopt" );
extern char *optarg;
extern int optind, opterr, optopt;
char * ctermid(char *);
__attribute__((__deprecated__)) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)))
void * brk(const void *);
int chroot(const char *) ;
char * crypt(const char *, const char *);
void encrypt(char *, int) __asm("_" "encrypt" );
int fchdir(int);
long gethostid(void);
pid_t getpgid(pid_t);
pid_t getsid(pid_t);
int getdtablesize(void) ;
int getpagesize(void) __attribute__((__const__)) ;
char * getpass(const char *) ;
char * getwd(char *) ;
int lchown(const char *, uid_t, gid_t) __asm("_" "lchown" );
int lockf(int, int, off_t) __asm("_" "lockf" );
int nice(int) __asm("_" "nice" );
ssize_t pread(int __fd, void * __buf, size_t __nbyte, off_t __offset) __asm("_" "pread" );
ssize_t pwrite(int __fd, const void * __buf, size_t __nbyte, off_t __offset) __asm("_" "pwrite" );
__attribute__((__deprecated__)) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)))
void * sbrk(int);
pid_t setpgrp(void) __asm("_" "setpgrp" );
int setregid(gid_t, gid_t) __asm("_" "setregid" );
int setreuid(uid_t, uid_t) __asm("_" "setreuid" );
void swab(const void * restrict , void * restrict , ssize_t __nbytes);
void sync(void);
int truncate(const char *, off_t);
useconds_t ualarm(useconds_t, useconds_t);
int usleep(useconds_t) __asm("_" "usleep" );
__attribute__((__deprecated__("Use posix_spawn or fork")))
pid_t vfork(void) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int fsync(int) __asm("_" "fsync" );
int ftruncate(int, off_t);
int getlogin_r(char *, size_t __namelen);
int fchown(int, uid_t, gid_t);
int gethostname(char *, size_t __namelen);
ssize_t readlink(const char * restrict, char * restrict, size_t __bufsize);
int setegid(gid_t);
int seteuid(uid_t);
int symlink(const char *, const char *);
typedef struct fd_set {
 __int32_t fds_bits[((((1024) % ((sizeof(__int32_t) * 8))) == 0) ? ((1024) / ((sizeof(__int32_t) * 8))) : (((1024) / ((sizeof(__int32_t) * 8))) + 1))];
} fd_set;
int __darwin_check_fd_set_overflow(int, const void *, int) __attribute__((availability(macos,introduced=11.0))) __attribute__((availability(ios,introduced=14.0))) __attribute__((availability(tvos,introduced=14.0))) __attribute__((availability(watchos,introduced=7.0)));
inline __attribute__ ((__always_inline__)) int
__darwin_check_fd_set(int _a, const void *_b)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
 if ((uintptr_t)&__darwin_check_fd_set_overflow != (uintptr_t) 0) {
  return __darwin_check_fd_set_overflow(_a, _b, 0);
 } else {
  return 1;
 }
#pragma clang diagnostic pop
}
inline __attribute__ ((__always_inline__)) int
__darwin_fd_isset(int _fd, const struct fd_set *_p)
{
 if (__darwin_check_fd_set(_fd, (const void *) _p)) {
  return _p->fds_bits[(unsigned long)_fd / (sizeof(__int32_t) * 8)] & ((__int32_t)(((unsigned long)1) << ((unsigned long)_fd % (sizeof(__int32_t) * 8))));
 }
 return 0;
}
inline __attribute__ ((__always_inline__)) void
__darwin_fd_set(int _fd, struct fd_set *const _p)
{
 if (__darwin_check_fd_set(_fd, (const void *) _p)) {
  (_p->fds_bits[(unsigned long)_fd / (sizeof(__int32_t) * 8)] |= ((__int32_t)(((unsigned long)1) << ((unsigned long)_fd % (sizeof(__int32_t) * 8)))));
 }
}
inline __attribute__ ((__always_inline__)) void
__darwin_fd_clr(int _fd, struct fd_set *const _p)
{
 if (__darwin_check_fd_set(_fd, (const void *) _p)) {
  (_p->fds_bits[(unsigned long)_fd / (sizeof(__int32_t) * 8)] &= ~((__int32_t)(((unsigned long)1) << ((unsigned long)_fd % (sizeof(__int32_t) * 8)))));
 }
}
struct timespec
{
 __darwin_time_t tv_sec;
 long tv_nsec;
};
typedef __darwin_time_t time_t;
typedef __darwin_suseconds_t suseconds_t;
int pselect(int, fd_set * restrict, fd_set * restrict,
    fd_set * restrict, const struct timespec * restrict,
    const sigset_t * restrict)
__asm("_" "pselect" )
;
int select(int, fd_set * restrict, fd_set * restrict,
    fd_set * restrict, struct timeval * restrict)
__asm("_" "select" )
;
typedef __darwin_uuid_t uuid_t;
void _Exit(int) __attribute__((__noreturn__));
int accessx_np(const struct accessx_descriptor *, size_t __sz, int *, uid_t);
int acct(const char *);
int add_profil(char *, size_t __bufsiz, unsigned long, unsigned int) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
void endusershell(void);
int execvP(const char * __file, const char * __searchpath, char * const * __argv) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
char * fflagstostr(unsigned long);
int getdomainname(char *, int __namelen);
int getgrouplist(const char *, int, int *, int *__ngroups);
int gethostuuid(uuid_t, const struct timespec *) __attribute__((availability(macos,introduced=10.5))) __attribute__((availability(ios,unavailable))) __attribute__((availability(tvos,unavailable))) __attribute__((availability(watchos,unavailable)));

mode_t getmode(const void *, mode_t);
int getpeereid(int, uid_t *, gid_t *);
int getsgroups_np(int *, uuid_t);
char * getusershell(void);
int getwgroups_np(int *, uuid_t);
int initgroups(const char *, int);
int issetugid(void);
char * mkdtemp(char *);
int mknod(const char *, mode_t, dev_t);
int mkpath_np(const char *path, mode_t omode) __attribute__((availability(macosx,introduced=10.8)));
int mkpathat_np(int dfd, const char *path, mode_t omode)
  __attribute__((availability(macosx,introduced=10.12))) __attribute__((availability(ios,introduced=10.0)))
  __attribute__((availability(tvos,introduced=10.0))) __attribute__((availability(watchos,introduced=3.0)));
int mkstemp(char *);
int mkstemps(char *, int);
char * mktemp(char *);
int mkostemp(char * path, int oflags)
  __attribute__((availability(macosx,introduced=10.12))) __attribute__((availability(ios,introduced=10.0)))
  __attribute__((availability(tvos,introduced=10.0))) __attribute__((availability(watchos,introduced=3.0)));
int mkostemps(char * path, int slen, int oflags)
  __attribute__((availability(macosx,introduced=10.12))) __attribute__((availability(ios,introduced=10.0)))
  __attribute__((availability(tvos,introduced=10.0))) __attribute__((availability(watchos,introduced=3.0)));
int mkstemp_dprotected_np(char * path, int dpclass, int dpflags)
  __attribute__((availability(macosx,unavailable))) __attribute__((availability(ios,introduced=10.0)))
  __attribute__((availability(tvos,introduced=10.0))) __attribute__((availability(watchos,introduced=3.0)));
char * mkdtempat_np(int dfd, char * path)
  __attribute__((availability(macosx,introduced=10.13))) __attribute__((availability(ios,introduced=11.0)))
  __attribute__((availability(tvos,introduced=11.0))) __attribute__((availability(watchos,introduced=4.0)));
int mkstempsat_np(int dfd, char * path, int slen)
  __attribute__((availability(macosx,introduced=10.13))) __attribute__((availability(ios,introduced=11.0)))
  __attribute__((availability(tvos,introduced=11.0))) __attribute__((availability(watchos,introduced=4.0)));
int mkostempsat_np(int dfd, char * path, int slen, int oflags)
  __attribute__((availability(macosx,introduced=10.13))) __attribute__((availability(ios,introduced=11.0)))
  __attribute__((availability(tvos,introduced=11.0))) __attribute__((availability(watchos,introduced=4.0)));
int nfssvc(int, void *);
int profil(char *, size_t __bufsiz, unsigned long, unsigned int);
__attribute__((__deprecated__("Use of per-thread security contexts is error-prone and discouraged.")))
int pthread_setugid_np(uid_t, gid_t);
int pthread_getugid_np(uid_t *, gid_t *);
int reboot(int);
int revoke(const char *);
__attribute__((__deprecated__)) int rcmd(char * *, int, const char *, const char *, const char *, int *);
__attribute__((__deprecated__)) int rcmd_af(char * *, int, const char *, const char *, const char *, int *,
  int);
__attribute__((__deprecated__)) int rresvport(int *);
__attribute__((__deprecated__)) int rresvport_af(int *, int);
__attribute__((__deprecated__)) int iruserok(unsigned long, int, const char *, const char *);
__attribute__((__deprecated__)) int iruserok_sa(const void *, int, int, const char *, const char *);
__attribute__((__deprecated__)) int ruserok(const char *, int, const char *, const char *);
int setdomainname(const char *, int __namelen);
int setgroups(int, const gid_t *);
void sethostid(long);
int sethostname(const char *, int __namelen);
void setkey(const char *) __asm("_" "setkey" );
int setlogin(const char *);
void *setmode(const char *) __asm("_" "setmode" );
int setrgid(gid_t);
int setruid(uid_t);
int setsgroups_np(int, const uuid_t);
void setusershell(void);
int setwgroups_np(int, const uuid_t);
int strtofflags(char * *, unsigned long *, unsigned long *);
int swapon(const char *);
int ttyslot(void);
int undelete(const char *);
int unwhiteout(const char *);
void * valloc(size_t __size);
__attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)))
__attribute__((availability(ios,deprecated=10.0,message="syscall(2) is unsupported; " "please switch to a supported interface. For SYS_kdebug_trace use kdebug_signpost().")))
__attribute__((availability(macosx,deprecated=10.12,message="syscall(2) is unsupported; " "please switch to a supported interface. For SYS_kdebug_trace use kdebug_signpost().")))
int syscall(int, ...);
extern char *suboptarg;
int getsubopt(char * *, char * const *, char * *);
int fgetattrlist(int,void*,void *,size_t __attrBufSize,unsigned int) __attribute__((availability(macosx,introduced=10.6)));
int fsetattrlist(int,void*,void *,size_t __attrBufSize,unsigned int) __attribute__((availability(macosx,introduced=10.6)));
int getattrlist(const char*,void*,void *,size_t __attrBufSize,unsigned int) __asm("_" "getattrlist" );
int setattrlist(const char*,void*,void *,size_t __attrBufSize,unsigned int) __asm("_" "setattrlist" );
int exchangedata(const char*,const char*,unsigned int) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int getdirentriesattr(int,void*,void *,size_t __attrBufSize,unsigned int*,unsigned int*,unsigned int*,unsigned int) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
struct fssearchblock;
struct searchstate;
int searchfs(const char *, struct fssearchblock *, unsigned long *, unsigned int, unsigned int, struct searchstate *) __attribute__((availability(watchos,unavailable))) __attribute__((availability(tvos,unavailable)));
int fsctl(const char *,unsigned long,void *,unsigned int);
int ffsctl(int,unsigned long,void *,unsigned int) __attribute__((availability(macosx,introduced=10.6)));
int fsync_volume_np(int, int) __attribute__((availability(macosx,introduced=10.8)));
int sync_volume_np(const char *, int) __attribute__((availability(macosx,introduced=10.8)));
extern int optreset;
typedef __builtin_va_list __gnuc_va_list;
typedef __builtin_va_list va_list;
typedef struct Vector2 {
    float x;
    float y;
} Vector2;
typedef struct Vector3 {
    float x;
    float y;
    float z;
} Vector3;
typedef struct Vector4 {
    float x;
    float y;
    float z;
    float w;
} Vector4;
typedef Vector4 Quaternion;
typedef struct Matrix {
    float m0, m4, m8, m12;
    float m1, m5, m9, m13;
    float m2, m6, m10, m14;
    float m3, m7, m11, m15;
} Matrix;
typedef struct Color {
    unsigned char r;
    unsigned char g;
    unsigned char b;
    unsigned char a;
} Color;
typedef struct Rectangle {
    float x;
    float y;
    float width;
    float height;
} Rectangle;
typedef struct Image {
    void *data;
    int width;
    int height;
    int mipmaps;
    int format;
} Image;
typedef struct Texture {
    unsigned int id;
    int width;
    int height;
    int mipmaps;
    int format;
} Texture;
typedef Texture Texture2D;
typedef Texture TextureCubemap;
typedef struct RenderTexture {
    unsigned int id;
    Texture texture;
    Texture depth;
} RenderTexture;
typedef RenderTexture RenderTexture2D;
typedef struct NPatchInfo {
    Rectangle source;
    int left;
    int top;
    int right;
    int bottom;
    int layout;
} NPatchInfo;
typedef struct GlyphInfo {
    int value;
    int offsetX;
    int offsetY;
    int advanceX;
    Image image;
} GlyphInfo;
typedef struct Font {
    int baseSize;
    int glyphCount;
    int glyphPadding;
    Texture2D texture;
    Rectangle *recs;
    GlyphInfo *glyphs;
} Font;
typedef struct Camera3D {
    Vector3 position;
    Vector3 target;
    Vector3 up;
    float fovy;
    int projection;
} Camera3D;
typedef Camera3D Camera;
typedef struct Camera2D {
    Vector2 offset;
    Vector2 target;
    float rotation;
    float zoom;
} Camera2D;
typedef struct Mesh {
    int vertexCount;
    int triangleCount;
    float *vertices;
    float *texcoords;
    float *texcoords2;
    float *normals;
    float *tangents;
    unsigned char *colors;
    unsigned short *indices;
    float *animVertices;
    float *animNormals;
    unsigned char *boneIds;
    float *boneWeights;
    Matrix *boneMatrices;
    int boneCount;
    unsigned int vaoId;
    unsigned int *vboId;
} Mesh;
typedef struct Shader {
    unsigned int id;
    int *locs;
} Shader;
typedef struct MaterialMap {
    Texture2D texture;
    Color color;
    float value;
} MaterialMap;
typedef struct Material {
    Shader shader;
    MaterialMap *maps;
    float params[4];
} Material;
typedef struct Transform {
    Vector3 translation;
    Quaternion rotation;
    Vector3 scale;
} Transform;
typedef struct BoneInfo {
    char name[32];
    int parent;
} BoneInfo;
typedef struct Model {
    Matrix transform;
    int meshCount;
    int materialCount;
    Mesh *meshes;
    Material *materials;
    int *meshMaterial;
    int boneCount;
    BoneInfo *bones;
    Transform *bindPose;
} Model;
typedef struct ModelAnimation {
    int boneCount;
    int frameCount;
    BoneInfo *bones;
    Transform **framePoses;
    char name[32];
} ModelAnimation;
typedef struct Ray {
    Vector3 position;
    Vector3 direction;
} Ray;
typedef struct RayCollision {
    _Bool hit;
    float distance;
    Vector3 point;
    Vector3 normal;
} RayCollision;
typedef struct BoundingBox {
    Vector3 min;
    Vector3 max;
} BoundingBox;
typedef struct Wave {
    unsigned int frameCount;
    unsigned int sampleRate;
    unsigned int sampleSize;
    unsigned int channels;
    void *data;
} Wave;
typedef struct rAudioBuffer rAudioBuffer;
typedef struct rAudioProcessor rAudioProcessor;
typedef struct AudioStream {
    rAudioBuffer *buffer;
    rAudioProcessor *processor;
    unsigned int sampleRate;
    unsigned int sampleSize;
    unsigned int channels;
} AudioStream;
typedef struct Sound {
    AudioStream stream;
    unsigned int frameCount;
} Sound;
typedef struct Music {
    AudioStream stream;
    unsigned int frameCount;
    _Bool looping;
    int ctxType;
    void *ctxData;
} Music;
typedef struct VrDeviceInfo {
    int hResolution;
    int vResolution;
    float hScreenSize;
    float vScreenSize;
    float eyeToScreenDistance;
    float lensSeparationDistance;
    float interpupillaryDistance;
    float lensDistortionValues[4];
    float chromaAbCorrection[4];
} VrDeviceInfo;
typedef struct VrStereoConfig {
    Matrix projection[2];
    Matrix viewOffset[2];
    float leftLensCenter[2];
    float rightLensCenter[2];
    float leftScreenCenter[2];
    float rightScreenCenter[2];
    float scale[2];
    float scaleIn[2];
} VrStereoConfig;
typedef struct FilePathList {
    unsigned int capacity;
    unsigned int count;
    char **paths;
} FilePathList;
typedef struct AutomationEvent {
    unsigned int frame;
    unsigned int type;
    int params[4];
} AutomationEvent;
typedef struct AutomationEventList {
    unsigned int capacity;
    unsigned int count;
    AutomationEvent *events;
} AutomationEventList;
typedef enum {
    FLAG_VSYNC_HINT = 0x00000040,
    FLAG_FULLSCREEN_MODE = 0x00000002,
    FLAG_WINDOW_RESIZABLE = 0x00000004,
    FLAG_WINDOW_UNDECORATED = 0x00000008,
    FLAG_WINDOW_HIDDEN = 0x00000080,
    FLAG_WINDOW_MINIMIZED = 0x00000200,
    FLAG_WINDOW_MAXIMIZED = 0x00000400,
    FLAG_WINDOW_UNFOCUSED = 0x00000800,
    FLAG_WINDOW_TOPMOST = 0x00001000,
    FLAG_WINDOW_ALWAYS_RUN = 0x00000100,
    FLAG_WINDOW_TRANSPARENT = 0x00000010,
    FLAG_WINDOW_HIGHDPI = 0x00002000,
    FLAG_WINDOW_MOUSE_PASSTHROUGH = 0x00004000,
    FLAG_BORDERLESS_WINDOWED_MODE = 0x00008000,
    FLAG_MSAA_4X_HINT = 0x00000020,
    FLAG_INTERLACED_HINT = 0x00010000
} ConfigFlags;
typedef enum {
    LOG_ALL = 0,
    LOG_TRACE,
    LOG_DEBUG,
    LOG_INFO,
    LOG_WARNING,
    LOG_ERROR,
    LOG_FATAL,
    LOG_NONE
} TraceLogLevel;
typedef enum {
    KEY_NULL = 0,
    KEY_APOSTROPHE = 39,
    KEY_COMMA = 44,
    KEY_MINUS = 45,
    KEY_PERIOD = 46,
    KEY_SLASH = 47,
    KEY_ZERO = 48,
    KEY_ONE = 49,
    KEY_TWO = 50,
    KEY_THREE = 51,
    KEY_FOUR = 52,
    KEY_FIVE = 53,
    KEY_SIX = 54,
    KEY_SEVEN = 55,
    KEY_EIGHT = 56,
    KEY_NINE = 57,
    KEY_SEMICOLON = 59,
    KEY_EQUAL = 61,
    KEY_A = 65,
    KEY_B = 66,
    KEY_C = 67,
    KEY_D = 68,
    KEY_E = 69,
    KEY_F = 70,
    KEY_G = 71,
    KEY_H = 72,
    KEY_I = 73,
    KEY_J = 74,
    KEY_K = 75,
    KEY_L = 76,
    KEY_M = 77,
    KEY_N = 78,
    KEY_O = 79,
    KEY_P = 80,
    KEY_Q = 81,
    KEY_R = 82,
    KEY_S = 83,
    KEY_T = 84,
    KEY_U = 85,
    KEY_V = 86,
    KEY_W = 87,
    KEY_X = 88,
    KEY_Y = 89,
    KEY_Z = 90,
    KEY_LEFT_BRACKET = 91,
    KEY_BACKSLASH = 92,
    KEY_RIGHT_BRACKET = 93,
    KEY_GRAVE = 96,
    KEY_SPACE = 32,
    KEY_ESCAPE = 256,
    KEY_ENTER = 257,
    KEY_TAB = 258,
    KEY_BACKSPACE = 259,
    KEY_INSERT = 260,
    KEY_DELETE = 261,
    KEY_RIGHT = 262,
    KEY_LEFT = 263,
    KEY_DOWN = 264,
    KEY_UP = 265,
    KEY_PAGE_UP = 266,
    KEY_PAGE_DOWN = 267,
    KEY_HOME = 268,
    KEY_END = 269,
    KEY_CAPS_LOCK = 280,
    KEY_SCROLL_LOCK = 281,
    KEY_NUM_LOCK = 282,
    KEY_PRINT_SCREEN = 283,
    KEY_PAUSE = 284,
    KEY_F1 = 290,
    KEY_F2 = 291,
    KEY_F3 = 292,
    KEY_F4 = 293,
    KEY_F5 = 294,
    KEY_F6 = 295,
    KEY_F7 = 296,
    KEY_F8 = 297,
    KEY_F9 = 298,
    KEY_F10 = 299,
    KEY_F11 = 300,
    KEY_F12 = 301,
    KEY_LEFT_SHIFT = 340,
    KEY_LEFT_CONTROL = 341,
    KEY_LEFT_ALT = 342,
    KEY_LEFT_SUPER = 343,
    KEY_RIGHT_SHIFT = 344,
    KEY_RIGHT_CONTROL = 345,
    KEY_RIGHT_ALT = 346,
    KEY_RIGHT_SUPER = 347,
    KEY_KB_MENU = 348,
    KEY_KP_0 = 320,
    KEY_KP_1 = 321,
    KEY_KP_2 = 322,
    KEY_KP_3 = 323,
    KEY_KP_4 = 324,
    KEY_KP_5 = 325,
    KEY_KP_6 = 326,
    KEY_KP_7 = 327,
    KEY_KP_8 = 328,
    KEY_KP_9 = 329,
    KEY_KP_DECIMAL = 330,
    KEY_KP_DIVIDE = 331,
    KEY_KP_MULTIPLY = 332,
    KEY_KP_SUBTRACT = 333,
    KEY_KP_ADD = 334,
    KEY_KP_ENTER = 335,
    KEY_KP_EQUAL = 336,
    KEY_BACK = 4,
    KEY_MENU = 5,
    KEY_VOLUME_UP = 24,
    KEY_VOLUME_DOWN = 25
} KeyboardKey;
typedef enum {
    MOUSE_BUTTON_LEFT = 0,
    MOUSE_BUTTON_RIGHT = 1,
    MOUSE_BUTTON_MIDDLE = 2,
    MOUSE_BUTTON_SIDE = 3,
    MOUSE_BUTTON_EXTRA = 4,
    MOUSE_BUTTON_FORWARD = 5,
    MOUSE_BUTTON_BACK = 6,
} MouseButton;
typedef enum {
    MOUSE_CURSOR_DEFAULT = 0,
    MOUSE_CURSOR_ARROW = 1,
    MOUSE_CURSOR_IBEAM = 2,
    MOUSE_CURSOR_CROSSHAIR = 3,
    MOUSE_CURSOR_POINTING_HAND = 4,
    MOUSE_CURSOR_RESIZE_EW = 5,
    MOUSE_CURSOR_RESIZE_NS = 6,
    MOUSE_CURSOR_RESIZE_NWSE = 7,
    MOUSE_CURSOR_RESIZE_NESW = 8,
    MOUSE_CURSOR_RESIZE_ALL = 9,
    MOUSE_CURSOR_NOT_ALLOWED = 10
} MouseCursor;
typedef enum {
    GAMEPAD_BUTTON_UNKNOWN = 0,
    GAMEPAD_BUTTON_LEFT_FACE_UP,
    GAMEPAD_BUTTON_LEFT_FACE_RIGHT,
    GAMEPAD_BUTTON_LEFT_FACE_DOWN,
    GAMEPAD_BUTTON_LEFT_FACE_LEFT,
    GAMEPAD_BUTTON_RIGHT_FACE_UP,
    GAMEPAD_BUTTON_RIGHT_FACE_RIGHT,
    GAMEPAD_BUTTON_RIGHT_FACE_DOWN,
    GAMEPAD_BUTTON_RIGHT_FACE_LEFT,
    GAMEPAD_BUTTON_LEFT_TRIGGER_1,
    GAMEPAD_BUTTON_LEFT_TRIGGER_2,
    GAMEPAD_BUTTON_RIGHT_TRIGGER_1,
    GAMEPAD_BUTTON_RIGHT_TRIGGER_2,
    GAMEPAD_BUTTON_MIDDLE_LEFT,
    GAMEPAD_BUTTON_MIDDLE,
    GAMEPAD_BUTTON_MIDDLE_RIGHT,
    GAMEPAD_BUTTON_LEFT_THUMB,
    GAMEPAD_BUTTON_RIGHT_THUMB
} GamepadButton;
typedef enum {
    GAMEPAD_AXIS_LEFT_X = 0,
    GAMEPAD_AXIS_LEFT_Y = 1,
    GAMEPAD_AXIS_RIGHT_X = 2,
    GAMEPAD_AXIS_RIGHT_Y = 3,
    GAMEPAD_AXIS_LEFT_TRIGGER = 4,
    GAMEPAD_AXIS_RIGHT_TRIGGER = 5
} GamepadAxis;
typedef enum {
    MATERIAL_MAP_ALBEDO = 0,
    MATERIAL_MAP_METALNESS,
    MATERIAL_MAP_NORMAL,
    MATERIAL_MAP_ROUGHNESS,
    MATERIAL_MAP_OCCLUSION,
    MATERIAL_MAP_EMISSION,
    MATERIAL_MAP_HEIGHT,
    MATERIAL_MAP_CUBEMAP,
    MATERIAL_MAP_IRRADIANCE,
    MATERIAL_MAP_PREFILTER,
    MATERIAL_MAP_BRDF
} MaterialMapIndex;
typedef enum {
    SHADER_LOC_VERTEX_POSITION = 0,
    SHADER_LOC_VERTEX_TEXCOORD01,
    SHADER_LOC_VERTEX_TEXCOORD02,
    SHADER_LOC_VERTEX_NORMAL,
    SHADER_LOC_VERTEX_TANGENT,
    SHADER_LOC_VERTEX_COLOR,
    SHADER_LOC_MATRIX_MVP,
    SHADER_LOC_MATRIX_VIEW,
    SHADER_LOC_MATRIX_PROJECTION,
    SHADER_LOC_MATRIX_MODEL,
    SHADER_LOC_MATRIX_NORMAL,
    SHADER_LOC_VECTOR_VIEW,
    SHADER_LOC_COLOR_DIFFUSE,
    SHADER_LOC_COLOR_SPECULAR,
    SHADER_LOC_COLOR_AMBIENT,
    SHADER_LOC_MAP_ALBEDO,
    SHADER_LOC_MAP_METALNESS,
    SHADER_LOC_MAP_NORMAL,
    SHADER_LOC_MAP_ROUGHNESS,
    SHADER_LOC_MAP_OCCLUSION,
    SHADER_LOC_MAP_EMISSION,
    SHADER_LOC_MAP_HEIGHT,
    SHADER_LOC_MAP_CUBEMAP,
    SHADER_LOC_MAP_IRRADIANCE,
    SHADER_LOC_MAP_PREFILTER,
    SHADER_LOC_MAP_BRDF,
    SHADER_LOC_VERTEX_BONEIDS,
    SHADER_LOC_VERTEX_BONEWEIGHTS,
    SHADER_LOC_BONE_MATRICES
} ShaderLocationIndex;
typedef enum {
    SHADER_UNIFORM_FLOAT = 0,
    SHADER_UNIFORM_VEC2,
    SHADER_UNIFORM_VEC3,
    SHADER_UNIFORM_VEC4,
    SHADER_UNIFORM_INT,
    SHADER_UNIFORM_IVEC2,
    SHADER_UNIFORM_IVEC3,
    SHADER_UNIFORM_IVEC4,
    SHADER_UNIFORM_SAMPLER2D
} ShaderUniformDataType;
typedef enum {
    SHADER_ATTRIB_FLOAT = 0,
    SHADER_ATTRIB_VEC2,
    SHADER_ATTRIB_VEC3,
    SHADER_ATTRIB_VEC4
} ShaderAttributeDataType;
typedef enum {
    PIXELFORMAT_UNCOMPRESSED_GRAYSCALE = 1,
    PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA,
    PIXELFORMAT_UNCOMPRESSED_R5G6B5,
    PIXELFORMAT_UNCOMPRESSED_R8G8B8,
    PIXELFORMAT_UNCOMPRESSED_R5G5B5A1,
    PIXELFORMAT_UNCOMPRESSED_R4G4B4A4,
    PIXELFORMAT_UNCOMPRESSED_R8G8B8A8,
    PIXELFORMAT_UNCOMPRESSED_R32,
    PIXELFORMAT_UNCOMPRESSED_R32G32B32,
    PIXELFORMAT_UNCOMPRESSED_R32G32B32A32,
    PIXELFORMAT_UNCOMPRESSED_R16,
    PIXELFORMAT_UNCOMPRESSED_R16G16B16,
    PIXELFORMAT_UNCOMPRESSED_R16G16B16A16,
    PIXELFORMAT_COMPRESSED_DXT1_RGB,
    PIXELFORMAT_COMPRESSED_DXT1_RGBA,
    PIXELFORMAT_COMPRESSED_DXT3_RGBA,
    PIXELFORMAT_COMPRESSED_DXT5_RGBA,
    PIXELFORMAT_COMPRESSED_ETC1_RGB,
    PIXELFORMAT_COMPRESSED_ETC2_RGB,
    PIXELFORMAT_COMPRESSED_ETC2_EAC_RGBA,
    PIXELFORMAT_COMPRESSED_PVRT_RGB,
    PIXELFORMAT_COMPRESSED_PVRT_RGBA,
    PIXELFORMAT_COMPRESSED_ASTC_4x4_RGBA,
    PIXELFORMAT_COMPRESSED_ASTC_8x8_RGBA
} PixelFormat;
typedef enum {
    TEXTURE_FILTER_POINT = 0,
    TEXTURE_FILTER_BILINEAR,
    TEXTURE_FILTER_TRILINEAR,
    TEXTURE_FILTER_ANISOTROPIC_4X,
    TEXTURE_FILTER_ANISOTROPIC_8X,
    TEXTURE_FILTER_ANISOTROPIC_16X,
} TextureFilter;
typedef enum {
    TEXTURE_WRAP_REPEAT = 0,
    TEXTURE_WRAP_CLAMP,
    TEXTURE_WRAP_MIRROR_REPEAT,
    TEXTURE_WRAP_MIRROR_CLAMP
} TextureWrap;
typedef enum {
    CUBEMAP_LAYOUT_AUTO_DETECT = 0,
    CUBEMAP_LAYOUT_LINE_VERTICAL,
    CUBEMAP_LAYOUT_LINE_HORIZONTAL,
    CUBEMAP_LAYOUT_CROSS_THREE_BY_FOUR,
    CUBEMAP_LAYOUT_CROSS_FOUR_BY_THREE
} CubemapLayout;
typedef enum {
    FONT_DEFAULT = 0,
    FONT_BITMAP,
    FONT_SDF
} FontType;
typedef enum {
    BLEND_ALPHA = 0,
    BLEND_ADDITIVE,
    BLEND_MULTIPLIED,
    BLEND_ADD_COLORS,
    BLEND_SUBTRACT_COLORS,
    BLEND_ALPHA_PREMULTIPLY,
    BLEND_CUSTOM,
    BLEND_CUSTOM_SEPARATE
} BlendMode;
typedef enum {
    GESTURE_NONE = 0,
    GESTURE_TAP = 1,
    GESTURE_DOUBLETAP = 2,
    GESTURE_HOLD = 4,
    GESTURE_DRAG = 8,
    GESTURE_SWIPE_RIGHT = 16,
    GESTURE_SWIPE_LEFT = 32,
    GESTURE_SWIPE_UP = 64,
    GESTURE_SWIPE_DOWN = 128,
    GESTURE_PINCH_IN = 256,
    GESTURE_PINCH_OUT = 512
} Gesture;
typedef enum {
    CAMERA_CUSTOM = 0,
    CAMERA_FREE,
    CAMERA_ORBITAL,
    CAMERA_FIRST_PERSON,
    CAMERA_THIRD_PERSON
} CameraMode;
typedef enum {
    CAMERA_PERSPECTIVE = 0,
    CAMERA_ORTHOGRAPHIC
} CameraProjection;
typedef enum {
    NPATCH_NINE_PATCH = 0,
    NPATCH_THREE_PATCH_VERTICAL,
    NPATCH_THREE_PATCH_HORIZONTAL
} NPatchLayout;
typedef void (*TraceLogCallback)(int logLevel, const char *text, va_list args);
typedef unsigned char *(*LoadFileDataCallback)(const char *fileName, int *dataSize);
typedef _Bool (*SaveFileDataCallback)(const char *fileName, void *data, int dataSize);
typedef char *(*LoadFileTextCallback)(const char *fileName);
typedef _Bool (*SaveFileTextCallback)(const char *fileName, char *text);
      void InitWindow(int width, int height, const char *title);
      void CloseWindow(void);
      _Bool WindowShouldClose(void);
      _Bool IsWindowReady(void);
      _Bool IsWindowFullscreen(void);
      _Bool IsWindowHidden(void);
      _Bool IsWindowMinimized(void);
      _Bool IsWindowMaximized(void);
      _Bool IsWindowFocused(void);
      _Bool IsWindowResized(void);
      _Bool IsWindowState(unsigned int flag);
      void SetWindowState(unsigned int flags);
      void ClearWindowState(unsigned int flags);
      void ToggleFullscreen(void);
      void ToggleBorderlessWindowed(void);
      void MaximizeWindow(void);
      void MinimizeWindow(void);
      void RestoreWindow(void);
      void SetWindowIcon(Image image);
      void SetWindowIcons(Image *images, int count);
      void SetWindowTitle(const char *title);
      void SetWindowPosition(int x, int y);
      void SetWindowMonitor(int monitor);
      void SetWindowMinSize(int width, int height);
      void SetWindowMaxSize(int width, int height);
      void SetWindowSize(int width, int height);
      void SetWindowOpacity(float opacity);
      void SetWindowFocused(void);
      void *GetWindowHandle(void);
      int GetScreenWidth(void);
      int GetScreenHeight(void);
      int GetRenderWidth(void);
      int GetRenderHeight(void);
      int GetMonitorCount(void);
      int GetCurrentMonitor(void);
      Vector2 GetMonitorPosition(int monitor);
      int GetMonitorWidth(int monitor);
      int GetMonitorHeight(int monitor);
      int GetMonitorPhysicalWidth(int monitor);
      int GetMonitorPhysicalHeight(int monitor);
      int GetMonitorRefreshRate(int monitor);
      Vector2 GetWindowPosition(void);
      Vector2 GetWindowScaleDPI(void);
      const char *GetMonitorName(int monitor);
      void SetClipboardText(const char *text);
      const char *GetClipboardText(void);
      Image GetClipboardImage(void);
      void EnableEventWaiting(void);
      void DisableEventWaiting(void);
      void ShowCursor(void);
      void HideCursor(void);
      _Bool IsCursorHidden(void);
      void EnableCursor(void);
      void DisableCursor(void);
      _Bool IsCursorOnScreen(void);
      void ClearBackground(Color color);
      void BeginDrawing(void);
      void EndDrawing(void);
      void BeginMode2D(Camera2D camera);
      void EndMode2D(void);
      void BeginMode3D(Camera3D camera);
      void EndMode3D(void);
      void BeginTextureMode(RenderTexture2D target);
      void EndTextureMode(void);
      void BeginShaderMode(Shader shader);
      void EndShaderMode(void);
      void BeginBlendMode(int mode);
      void EndBlendMode(void);
      void BeginScissorMode(int x, int y, int width, int height);
      void EndScissorMode(void);
      void BeginVrStereoMode(VrStereoConfig config);
      void EndVrStereoMode(void);
      VrStereoConfig LoadVrStereoConfig(VrDeviceInfo device);
      void UnloadVrStereoConfig(VrStereoConfig config);
      Shader LoadShader(const char *vsFileName, const char *fsFileName);
      Shader LoadShaderFromMemory(const char *vsCode, const char *fsCode);
      _Bool IsShaderValid(Shader shader);
      int GetShaderLocation(Shader shader, const char *uniformName);
      int GetShaderLocationAttrib(Shader shader, const char *attribName);
      void SetShaderValue(Shader shader, int locIndex, const void *value, int uniformType);
      void SetShaderValueV(Shader shader, int locIndex, const void *value, int uniformType, int count);
      void SetShaderValueMatrix(Shader shader, int locIndex, Matrix mat);
      void SetShaderValueTexture(Shader shader, int locIndex, Texture2D texture);
      void UnloadShader(Shader shader);
      Ray GetScreenToWorldRay(Vector2 position, Camera camera);
      Ray GetScreenToWorldRayEx(Vector2 position, Camera camera, int width, int height);
      Vector2 GetWorldToScreen(Vector3 position, Camera camera);
      Vector2 GetWorldToScreenEx(Vector3 position, Camera camera, int width, int height);
      Vector2 GetWorldToScreen2D(Vector2 position, Camera2D camera);
      Vector2 GetScreenToWorld2D(Vector2 position, Camera2D camera);
      Matrix GetCameraMatrix(Camera camera);
      Matrix GetCameraMatrix2D(Camera2D camera);
      void SetTargetFPS(int fps);
      float GetFrameTime(void);
      double GetTime(void);
      int GetFPS(void);
      void SwapScreenBuffer(void);
      void PollInputEvents(void);
      void WaitTime(double seconds);
      void SetRandomSeed(unsigned int seed);
      int GetRandomValue(int min, int max);
      int *LoadRandomSequence(unsigned int count, int min, int max);
      void UnloadRandomSequence(int *sequence);
      void TakeScreenshot(const char *fileName);
      void SetConfigFlags(unsigned int flags);
      void OpenURL(const char *url);
      void TraceLog(int logLevel, const char *text, ...);
      void SetTraceLogLevel(int logLevel);
      void *MemAlloc(unsigned int size);
      void *MemRealloc(void *ptr, unsigned int size);
      void MemFree(void *ptr);
      void SetTraceLogCallback(TraceLogCallback callback);
      void SetLoadFileDataCallback(LoadFileDataCallback callback);
      void SetSaveFileDataCallback(SaveFileDataCallback callback);
      void SetLoadFileTextCallback(LoadFileTextCallback callback);
      void SetSaveFileTextCallback(SaveFileTextCallback callback);
      unsigned char *LoadFileData(const char *fileName, int *dataSize);
      void UnloadFileData(unsigned char *data);
      _Bool SaveFileData(const char *fileName, void *data, int dataSize);
      _Bool ExportDataAsCode(const unsigned char *data, int dataSize, const char *fileName);
      char *LoadFileText(const char *fileName);
      void UnloadFileText(char *text);
      _Bool SaveFileText(const char *fileName, char *text);
      _Bool FileExists(const char *fileName);
      _Bool DirectoryExists(const char *dirPath);
      _Bool IsFileExtension(const char *fileName, const char *ext);
      int GetFileLength(const char *fileName);
      const char *GetFileExtension(const char *fileName);
      const char *GetFileName(const char *filePath);
      const char *GetFileNameWithoutExt(const char *filePath);
      const char *GetDirectoryPath(const char *filePath);
      const char *GetPrevDirectoryPath(const char *dirPath);
      const char *GetWorkingDirectory(void);
      const char *GetApplicationDirectory(void);
      int MakeDirectory(const char *dirPath);
      _Bool ChangeDirectory(const char *dir);
      _Bool IsPathFile(const char *path);
      _Bool IsFileNameValid(const char *fileName);
      FilePathList LoadDirectoryFiles(const char *dirPath);
      FilePathList LoadDirectoryFilesEx(const char *basePath, const char *filter, _Bool scanSubdirs);
      void UnloadDirectoryFiles(FilePathList files);
      _Bool IsFileDropped(void);
      FilePathList LoadDroppedFiles(void);
      void UnloadDroppedFiles(FilePathList files);
      long GetFileModTime(const char *fileName);
      unsigned char *CompressData(const unsigned char *data, int dataSize, int *compDataSize);
      unsigned char *DecompressData(const unsigned char *compData, int compDataSize, int *dataSize);
      char *EncodeDataBase64(const unsigned char *data, int dataSize, int *outputSize);
      unsigned char *DecodeDataBase64(const unsigned char *data, int *outputSize);
      unsigned int ComputeCRC32(unsigned char *data, int dataSize);
      unsigned int *ComputeMD5(unsigned char *data, int dataSize);
      unsigned int *ComputeSHA1(unsigned char *data, int dataSize);
      AutomationEventList LoadAutomationEventList(const char *fileName);
      void UnloadAutomationEventList(AutomationEventList list);
      _Bool ExportAutomationEventList(AutomationEventList list, const char *fileName);
      void SetAutomationEventList(AutomationEventList *list);
      void SetAutomationEventBaseFrame(int frame);
      void StartAutomationEventRecording(void);
      void StopAutomationEventRecording(void);
      void PlayAutomationEvent(AutomationEvent event);
      _Bool IsKeyPressed(int key);
      _Bool IsKeyPressedRepeat(int key);
      _Bool IsKeyDown(int key);
      _Bool IsKeyReleased(int key);
      _Bool IsKeyUp(int key);
      int GetKeyPressed(void);
      int GetCharPressed(void);
      void SetExitKey(int key);
      _Bool IsGamepadAvailable(int gamepad);
      const char *GetGamepadName(int gamepad);
      _Bool IsGamepadButtonPressed(int gamepad, int button);
      _Bool IsGamepadButtonDown(int gamepad, int button);
      _Bool IsGamepadButtonReleased(int gamepad, int button);
      _Bool IsGamepadButtonUp(int gamepad, int button);
      int GetGamepadButtonPressed(void);
      int GetGamepadAxisCount(int gamepad);
      float GetGamepadAxisMovement(int gamepad, int axis);
      int SetGamepadMappings(const char *mappings);
      void SetGamepadVibration(int gamepad, float leftMotor, float rightMotor, float duration);
      _Bool IsMouseButtonPressed(int button);
      _Bool IsMouseButtonDown(int button);
      _Bool IsMouseButtonReleased(int button);
      _Bool IsMouseButtonUp(int button);
      int GetMouseX(void);
      int GetMouseY(void);
      Vector2 GetMousePosition(void);
      Vector2 GetMouseDelta(void);
      void SetMousePosition(int x, int y);
      void SetMouseOffset(int offsetX, int offsetY);
      void SetMouseScale(float scaleX, float scaleY);
      float GetMouseWheelMove(void);
      Vector2 GetMouseWheelMoveV(void);
      void SetMouseCursor(int cursor);
      int GetTouchX(void);
      int GetTouchY(void);
      Vector2 GetTouchPosition(int index);
      int GetTouchPointId(int index);
      int GetTouchPointCount(void);
      void SetGesturesEnabled(unsigned int flags);
      _Bool IsGestureDetected(unsigned int gesture);
      int GetGestureDetected(void);
      float GetGestureHoldDuration(void);
      Vector2 GetGestureDragVector(void);
      float GetGestureDragAngle(void);
      Vector2 GetGesturePinchVector(void);
      float GetGesturePinchAngle(void);
      void UpdateCamera(Camera *camera, int mode);
      void UpdateCameraPro(Camera *camera, Vector3 movement, Vector3 rotation, float zoom);
      void SetShapesTexture(Texture2D texture, Rectangle source);
      Texture2D GetShapesTexture(void);
      Rectangle GetShapesTextureRectangle(void);
      void DrawPixel(int posX, int posY, Color color);
      void DrawPixelV(Vector2 position, Color color);
      void DrawLine(int startPosX, int startPosY, int endPosX, int endPosY, Color color);
      void DrawLineV(Vector2 startPos, Vector2 endPos, Color color);
      void DrawLineEx(Vector2 startPos, Vector2 endPos, float thick, Color color);
      void DrawLineStrip(const Vector2 *points, int pointCount, Color color);
      void DrawLineBezier(Vector2 startPos, Vector2 endPos, float thick, Color color);
      void DrawCircle(int centerX, int centerY, float radius, Color color);
      void DrawCircleSector(Vector2 center, float radius, float startAngle, float endAngle, int segments, Color color);
      void DrawCircleSectorLines(Vector2 center, float radius, float startAngle, float endAngle, int segments, Color color);
      void DrawCircleGradient(int centerX, int centerY, float radius, Color inner, Color outer);
      void DrawCircleV(Vector2 center, float radius, Color color);
      void DrawCircleLines(int centerX, int centerY, float radius, Color color);
      void DrawCircleLinesV(Vector2 center, float radius, Color color);
      void DrawEllipse(int centerX, int centerY, float radiusH, float radiusV, Color color);
      void DrawEllipseLines(int centerX, int centerY, float radiusH, float radiusV, Color color);
      void DrawRing(Vector2 center, float innerRadius, float outerRadius, float startAngle, float endAngle, int segments, Color color);
      void DrawRingLines(Vector2 center, float innerRadius, float outerRadius, float startAngle, float endAngle, int segments, Color color);
      void DrawRectangle(int posX, int posY, int width, int height, Color color);
      void DrawRectangleV(Vector2 position, Vector2 size, Color color);
      void DrawRectangleRec(Rectangle rec, Color color);
      void DrawRectanglePro(Rectangle rec, Vector2 origin, float rotation, Color color);
      void DrawRectangleGradientV(int posX, int posY, int width, int height, Color top, Color bottom);
      void DrawRectangleGradientH(int posX, int posY, int width, int height, Color left, Color right);
      void DrawRectangleGradientEx(Rectangle rec, Color topLeft, Color bottomLeft, Color topRight, Color bottomRight);
      void DrawRectangleLines(int posX, int posY, int width, int height, Color color);
      void DrawRectangleLinesEx(Rectangle rec, float lineThick, Color color);
      void DrawRectangleRounded(Rectangle rec, float roundness, int segments, Color color);
      void DrawRectangleRoundedLines(Rectangle rec, float roundness, int segments, Color color);
      void DrawRectangleRoundedLinesEx(Rectangle rec, float roundness, int segments, float lineThick, Color color);
      void DrawTriangle(Vector2 v1, Vector2 v2, Vector2 v3, Color color);
      void DrawTriangleLines(Vector2 v1, Vector2 v2, Vector2 v3, Color color);
      void DrawTriangleFan(const Vector2 *points, int pointCount, Color color);
      void DrawTriangleStrip(const Vector2 *points, int pointCount, Color color);
      void DrawPoly(Vector2 center, int sides, float radius, float rotation, Color color);
      void DrawPolyLines(Vector2 center, int sides, float radius, float rotation, Color color);
      void DrawPolyLinesEx(Vector2 center, int sides, float radius, float rotation, float lineThick, Color color);
      void DrawSplineLinear(const Vector2 *points, int pointCount, float thick, Color color);
      void DrawSplineBasis(const Vector2 *points, int pointCount, float thick, Color color);
      void DrawSplineCatmullRom(const Vector2 *points, int pointCount, float thick, Color color);
      void DrawSplineBezierQuadratic(const Vector2 *points, int pointCount, float thick, Color color);
      void DrawSplineBezierCubic(const Vector2 *points, int pointCount, float thick, Color color);
      void DrawSplineSegmentLinear(Vector2 p1, Vector2 p2, float thick, Color color);
      void DrawSplineSegmentBasis(Vector2 p1, Vector2 p2, Vector2 p3, Vector2 p4, float thick, Color color);
      void DrawSplineSegmentCatmullRom(Vector2 p1, Vector2 p2, Vector2 p3, Vector2 p4, float thick, Color color);
      void DrawSplineSegmentBezierQuadratic(Vector2 p1, Vector2 c2, Vector2 p3, float thick, Color color);
      void DrawSplineSegmentBezierCubic(Vector2 p1, Vector2 c2, Vector2 c3, Vector2 p4, float thick, Color color);
      Vector2 GetSplinePointLinear(Vector2 startPos, Vector2 endPos, float t);
      Vector2 GetSplinePointBasis(Vector2 p1, Vector2 p2, Vector2 p3, Vector2 p4, float t);
      Vector2 GetSplinePointCatmullRom(Vector2 p1, Vector2 p2, Vector2 p3, Vector2 p4, float t);
      Vector2 GetSplinePointBezierQuad(Vector2 p1, Vector2 c2, Vector2 p3, float t);
      Vector2 GetSplinePointBezierCubic(Vector2 p1, Vector2 c2, Vector2 c3, Vector2 p4, float t);
      _Bool CheckCollisionRecs(Rectangle rec1, Rectangle rec2);
      _Bool CheckCollisionCircles(Vector2 center1, float radius1, Vector2 center2, float radius2);
      _Bool CheckCollisionCircleRec(Vector2 center, float radius, Rectangle rec);
      _Bool CheckCollisionCircleLine(Vector2 center, float radius, Vector2 p1, Vector2 p2);
      _Bool CheckCollisionPointRec(Vector2 point, Rectangle rec);
      _Bool CheckCollisionPointCircle(Vector2 point, Vector2 center, float radius);
      _Bool CheckCollisionPointTriangle(Vector2 point, Vector2 p1, Vector2 p2, Vector2 p3);
      _Bool CheckCollisionPointLine(Vector2 point, Vector2 p1, Vector2 p2, int threshold);
      _Bool CheckCollisionPointPoly(Vector2 point, const Vector2 *points, int pointCount);
      _Bool CheckCollisionLines(Vector2 startPos1, Vector2 endPos1, Vector2 startPos2, Vector2 endPos2, Vector2 *collisionPoint);
      Rectangle GetCollisionRec(Rectangle rec1, Rectangle rec2);
      Image LoadImage(const char *fileName);
      Image LoadImageRaw(const char *fileName, int width, int height, int format, int headerSize);
      Image LoadImageAnim(const char *fileName, int *frames);
      Image LoadImageAnimFromMemory(const char *fileType, const unsigned char *fileData, int dataSize, int *frames);
      Image LoadImageFromMemory(const char *fileType, const unsigned char *fileData, int dataSize);
      Image LoadImageFromTexture(Texture2D texture);
      Image LoadImageFromScreen(void);
      _Bool IsImageValid(Image image);
      void UnloadImage(Image image);
      _Bool ExportImage(Image image, const char *fileName);
      unsigned char *ExportImageToMemory(Image image, const char *fileType, int *fileSize);
      _Bool ExportImageAsCode(Image image, const char *fileName);
      Image GenImageColor(int width, int height, Color color);
      Image GenImageGradientLinear(int width, int height, int direction, Color start, Color end);
      Image GenImageGradientRadial(int width, int height, float density, Color inner, Color outer);
      Image GenImageGradientSquare(int width, int height, float density, Color inner, Color outer);
      Image GenImageChecked(int width, int height, int checksX, int checksY, Color col1, Color col2);
      Image GenImageWhiteNoise(int width, int height, float factor);
      Image GenImagePerlinNoise(int width, int height, int offsetX, int offsetY, float scale);
      Image GenImageCellular(int width, int height, int tileSize);
      Image GenImageText(int width, int height, const char *text);
      Image ImageCopy(Image image);
      Image ImageFromImage(Image image, Rectangle rec);
      Image ImageFromChannel(Image image, int selectedChannel);
      Image ImageText(const char *text, int fontSize, Color color);
      Image ImageTextEx(Font font, const char *text, float fontSize, float spacing, Color tint);
      void ImageFormat(Image *image, int newFormat);
      void ImageToPOT(Image *image, Color fill);
      void ImageCrop(Image *image, Rectangle crop);
      void ImageAlphaCrop(Image *image, float threshold);
      void ImageAlphaClear(Image *image, Color color, float threshold);
      void ImageAlphaMask(Image *image, Image alphaMask);
      void ImageAlphaPremultiply(Image *image);
      void ImageBlurGaussian(Image *image, int blurSize);
      void ImageKernelConvolution(Image *image, const float *kernel, int kernelSize);
      void ImageResize(Image *image, int newWidth, int newHeight);
      void ImageResizeNN(Image *image, int newWidth,int newHeight);
      void ImageResizeCanvas(Image *image, int newWidth, int newHeight, int offsetX, int offsetY, Color fill);
      void ImageMipmaps(Image *image);
      void ImageDither(Image *image, int rBpp, int gBpp, int bBpp, int aBpp);
      void ImageFlipVertical(Image *image);
      void ImageFlipHorizontal(Image *image);
      void ImageRotate(Image *image, int degrees);
      void ImageRotateCW(Image *image);
      void ImageRotateCCW(Image *image);
      void ImageColorTint(Image *image, Color color);
      void ImageColorInvert(Image *image);
      void ImageColorGrayscale(Image *image);
      void ImageColorContrast(Image *image, float contrast);
      void ImageColorBrightness(Image *image, int brightness);
      void ImageColorReplace(Image *image, Color color, Color replace);
      Color *LoadImageColors(Image image);
      Color *LoadImagePalette(Image image, int maxPaletteSize, int *colorCount);
      void UnloadImageColors(Color *colors);
      void UnloadImagePalette(Color *colors);
      Rectangle GetImageAlphaBorder(Image image, float threshold);
      Color GetImageColor(Image image, int x, int y);
      void ImageClearBackground(Image *dst, Color color);
      void ImageDrawPixel(Image *dst, int posX, int posY, Color color);
      void ImageDrawPixelV(Image *dst, Vector2 position, Color color);
      void ImageDrawLine(Image *dst, int startPosX, int startPosY, int endPosX, int endPosY, Color color);
      void ImageDrawLineV(Image *dst, Vector2 start, Vector2 end, Color color);
      void ImageDrawLineEx(Image *dst, Vector2 start, Vector2 end, int thick, Color color);
      void ImageDrawCircle(Image *dst, int centerX, int centerY, int radius, Color color);
      void ImageDrawCircleV(Image *dst, Vector2 center, int radius, Color color);
      void ImageDrawCircleLines(Image *dst, int centerX, int centerY, int radius, Color color);
      void ImageDrawCircleLinesV(Image *dst, Vector2 center, int radius, Color color);
      void ImageDrawRectangle(Image *dst, int posX, int posY, int width, int height, Color color);
      void ImageDrawRectangleV(Image *dst, Vector2 position, Vector2 size, Color color);
      void ImageDrawRectangleRec(Image *dst, Rectangle rec, Color color);
      void ImageDrawRectangleLines(Image *dst, Rectangle rec, int thick, Color color);
      void ImageDrawTriangle(Image *dst, Vector2 v1, Vector2 v2, Vector2 v3, Color color);
      void ImageDrawTriangleEx(Image *dst, Vector2 v1, Vector2 v2, Vector2 v3, Color c1, Color c2, Color c3);
      void ImageDrawTriangleLines(Image *dst, Vector2 v1, Vector2 v2, Vector2 v3, Color color);
      void ImageDrawTriangleFan(Image *dst, Vector2 *points, int pointCount, Color color);
      void ImageDrawTriangleStrip(Image *dst, Vector2 *points, int pointCount, Color color);
      void ImageDraw(Image *dst, Image src, Rectangle srcRec, Rectangle dstRec, Color tint);
      void ImageDrawText(Image *dst, const char *text, int posX, int posY, int fontSize, Color color);
      void ImageDrawTextEx(Image *dst, Font font, const char *text, Vector2 position, float fontSize, float spacing, Color tint);
      Texture2D LoadTexture(const char *fileName);
      Texture2D LoadTextureFromImage(Image image);
      TextureCubemap LoadTextureCubemap(Image image, int layout);
      RenderTexture2D LoadRenderTexture(int width, int height);
      _Bool IsTextureValid(Texture2D texture);
      void UnloadTexture(Texture2D texture);
      _Bool IsRenderTextureValid(RenderTexture2D target);
      void UnloadRenderTexture(RenderTexture2D target);
      void UpdateTexture(Texture2D texture, const void *pixels);
      void UpdateTextureRec(Texture2D texture, Rectangle rec, const void *pixels);
      void GenTextureMipmaps(Texture2D *texture);
      void SetTextureFilter(Texture2D texture, int filter);
      void SetTextureWrap(Texture2D texture, int wrap);
      void DrawTexture(Texture2D texture, int posX, int posY, Color tint);
      void DrawTextureV(Texture2D texture, Vector2 position, Color tint);
      void DrawTextureEx(Texture2D texture, Vector2 position, float rotation, float scale, Color tint);
      void DrawTextureRec(Texture2D texture, Rectangle source, Vector2 position, Color tint);
      void DrawTexturePro(Texture2D texture, Rectangle source, Rectangle dest, Vector2 origin, float rotation, Color tint);
      void DrawTextureNPatch(Texture2D texture, NPatchInfo nPatchInfo, Rectangle dest, Vector2 origin, float rotation, Color tint);
      _Bool ColorIsEqual(Color col1, Color col2);
      Color Fade(Color color, float alpha);
      int ColorToInt(Color color);
      Vector4 ColorNormalize(Color color);
      Color ColorFromNormalized(Vector4 normalized);
      Vector3 ColorToHSV(Color color);
      Color ColorFromHSV(float hue, float saturation, float value);
      Color ColorTint(Color color, Color tint);
      Color ColorBrightness(Color color, float factor);
      Color ColorContrast(Color color, float contrast);
      Color ColorAlpha(Color color, float alpha);
      Color ColorAlphaBlend(Color dst, Color src, Color tint);
      Color ColorLerp(Color color1, Color color2, float factor);
      Color GetColor(unsigned int hexValue);
      Color GetPixelColor(void *srcPtr, int format);
      void SetPixelColor(void *dstPtr, Color color, int format);
      int GetPixelDataSize(int width, int height, int format);
      Font GetFontDefault(void);
      Font LoadFont(const char *fileName);
      Font LoadFontEx(const char *fileName, int fontSize, int *codepoints, int codepointCount);
      Font LoadFontFromImage(Image image, Color key, int firstChar);
      Font LoadFontFromMemory(const char *fileType, const unsigned char *fileData, int dataSize, int fontSize, int *codepoints, int codepointCount);
      _Bool IsFontValid(Font font);
      GlyphInfo *LoadFontData(const unsigned char *fileData, int dataSize, int fontSize, int *codepoints, int codepointCount, int type);
      Image GenImageFontAtlas(const GlyphInfo *glyphs, Rectangle **glyphRecs, int glyphCount, int fontSize, int padding, int packMethod);
      void UnloadFontData(GlyphInfo *glyphs, int glyphCount);
      void UnloadFont(Font font);
      _Bool ExportFontAsCode(Font font, const char *fileName);
      void DrawFPS(int posX, int posY);
      void DrawText(const char *text, int posX, int posY, int fontSize, Color color);
      void DrawTextEx(Font font, const char *text, Vector2 position, float fontSize, float spacing, Color tint);
      void DrawTextPro(Font font, const char *text, Vector2 position, Vector2 origin, float rotation, float fontSize, float spacing, Color tint);
      void DrawTextCodepoint(Font font, int codepoint, Vector2 position, float fontSize, Color tint);
      void DrawTextCodepoints(Font font, const int *codepoints, int codepointCount, Vector2 position, float fontSize, float spacing, Color tint);
      void SetTextLineSpacing(int spacing);
      int MeasureText(const char *text, int fontSize);
      Vector2 MeasureTextEx(Font font, const char *text, float fontSize, float spacing);
      int GetGlyphIndex(Font font, int codepoint);
      GlyphInfo GetGlyphInfo(Font font, int codepoint);
      Rectangle GetGlyphAtlasRec(Font font, int codepoint);
      char *LoadUTF8(const int *codepoints, int length);
      void UnloadUTF8(char *text);
      int *LoadCodepoints(const char *text, int *count);
      void UnloadCodepoints(int *codepoints);
      int GetCodepointCount(const char *text);
      int GetCodepoint(const char *text, int *codepointSize);
      int GetCodepointNext(const char *text, int *codepointSize);
      int GetCodepointPrevious(const char *text, int *codepointSize);
      const char *CodepointToUTF8(int codepoint, int *utf8Size);
      int TextCopy(char *dst, const char *src);
      _Bool TextIsEqual(const char *text1, const char *text2);
      unsigned int TextLength(const char *text);
      const char *TextFormat(const char *text, ...);
      const char *TextSubtext(const char *text, int position, int length);
      char *TextReplace(const char *text, const char *replace, const char *by);
      char *TextInsert(const char *text, const char *insert, int position);
      const char *TextJoin(const char **textList, int count, const char *delimiter);
      const char **TextSplit(const char *text, char delimiter, int *count);
      void TextAppend(char *text, const char *append, int *position);
      int TextFindIndex(const char *text, const char *find);
      const char *TextToUpper(const char *text);
      const char *TextToLower(const char *text);
      const char *TextToPascal(const char *text);
      const char *TextToSnake(const char *text);
      const char *TextToCamel(const char *text);
      int TextToInteger(const char *text);
      float TextToFloat(const char *text);
      void DrawLine3D(Vector3 startPos, Vector3 endPos, Color color);
      void DrawPoint3D(Vector3 position, Color color);
      void DrawCircle3D(Vector3 center, float radius, Vector3 rotationAxis, float rotationAngle, Color color);
      void DrawTriangle3D(Vector3 v1, Vector3 v2, Vector3 v3, Color color);
      void DrawTriangleStrip3D(const Vector3 *points, int pointCount, Color color);
      void DrawCube(Vector3 position, float width, float height, float length, Color color);
      void DrawCubeV(Vector3 position, Vector3 size, Color color);
      void DrawCubeWires(Vector3 position, float width, float height, float length, Color color);
      void DrawCubeWiresV(Vector3 position, Vector3 size, Color color);
      void DrawSphere(Vector3 centerPos, float radius, Color color);
      void DrawSphereEx(Vector3 centerPos, float radius, int rings, int slices, Color color);
      void DrawSphereWires(Vector3 centerPos, float radius, int rings, int slices, Color color);
      void DrawCylinder(Vector3 position, float radiusTop, float radiusBottom, float height, int slices, Color color);
      void DrawCylinderEx(Vector3 startPos, Vector3 endPos, float startRadius, float endRadius, int sides, Color color);
      void DrawCylinderWires(Vector3 position, float radiusTop, float radiusBottom, float height, int slices, Color color);
      void DrawCylinderWiresEx(Vector3 startPos, Vector3 endPos, float startRadius, float endRadius, int sides, Color color);
      void DrawCapsule(Vector3 startPos, Vector3 endPos, float radius, int slices, int rings, Color color);
      void DrawCapsuleWires(Vector3 startPos, Vector3 endPos, float radius, int slices, int rings, Color color);
      void DrawPlane(Vector3 centerPos, Vector2 size, Color color);
      void DrawRay(Ray ray, Color color);
      void DrawGrid(int slices, float spacing);
      Model LoadModel(const char *fileName);
      Model LoadModelFromMesh(Mesh mesh);
      _Bool IsModelValid(Model model);
      void UnloadModel(Model model);
      BoundingBox GetModelBoundingBox(Model model);
      void DrawModel(Model model, Vector3 position, float scale, Color tint);
      void DrawModelEx(Model model, Vector3 position, Vector3 rotationAxis, float rotationAngle, Vector3 scale, Color tint);
      void DrawModelWires(Model model, Vector3 position, float scale, Color tint);
      void DrawModelWiresEx(Model model, Vector3 position, Vector3 rotationAxis, float rotationAngle, Vector3 scale, Color tint);
      void DrawModelPoints(Model model, Vector3 position, float scale, Color tint);
      void DrawModelPointsEx(Model model, Vector3 position, Vector3 rotationAxis, float rotationAngle, Vector3 scale, Color tint);
      void DrawBoundingBox(BoundingBox box, Color color);
      void DrawBillboard(Camera camera, Texture2D texture, Vector3 position, float scale, Color tint);
      void DrawBillboardRec(Camera camera, Texture2D texture, Rectangle source, Vector3 position, Vector2 size, Color tint);
      void DrawBillboardPro(Camera camera, Texture2D texture, Rectangle source, Vector3 position, Vector3 up, Vector2 size, Vector2 origin, float rotation, Color tint);
      void UploadMesh(Mesh *mesh, _Bool dynamic);
      void UpdateMeshBuffer(Mesh mesh, int index, const void *data, int dataSize, int offset);
      void UnloadMesh(Mesh mesh);
      void DrawMesh(Mesh mesh, Material material, Matrix transform);
      void DrawMeshInstanced(Mesh mesh, Material material, const Matrix *transforms, int instances);
      BoundingBox GetMeshBoundingBox(Mesh mesh);
      void GenMeshTangents(Mesh *mesh);
      _Bool ExportMesh(Mesh mesh, const char *fileName);
      _Bool ExportMeshAsCode(Mesh mesh, const char *fileName);
      Mesh GenMeshPoly(int sides, float radius);
      Mesh GenMeshPlane(float width, float length, int resX, int resZ);
      Mesh GenMeshCube(float width, float height, float length);
      Mesh GenMeshSphere(float radius, int rings, int slices);
      Mesh GenMeshHemiSphere(float radius, int rings, int slices);
      Mesh GenMeshCylinder(float radius, float height, int slices);
      Mesh GenMeshCone(float radius, float height, int slices);
      Mesh GenMeshTorus(float radius, float size, int radSeg, int sides);
      Mesh GenMeshKnot(float radius, float size, int radSeg, int sides);
      Mesh GenMeshHeightmap(Image heightmap, Vector3 size);
      Mesh GenMeshCubicmap(Image cubicmap, Vector3 cubeSize);
      Material *LoadMaterials(const char *fileName, int *materialCount);
      Material LoadMaterialDefault(void);
      _Bool IsMaterialValid(Material material);
      void UnloadMaterial(Material material);
      void SetMaterialTexture(Material *material, int mapType, Texture2D texture);
      void SetModelMeshMaterial(Model *model, int meshId, int materialId);
      ModelAnimation *LoadModelAnimations(const char *fileName, int *animCount);
      void UpdateModelAnimation(Model model, ModelAnimation anim, int frame);
      void UpdateModelAnimationBones(Model model, ModelAnimation anim, int frame);
      void UnloadModelAnimation(ModelAnimation anim);
      void UnloadModelAnimations(ModelAnimation *animations, int animCount);
      _Bool IsModelAnimationValid(Model model, ModelAnimation anim);
      _Bool CheckCollisionSpheres(Vector3 center1, float radius1, Vector3 center2, float radius2);
      _Bool CheckCollisionBoxes(BoundingBox box1, BoundingBox box2);
      _Bool CheckCollisionBoxSphere(BoundingBox box, Vector3 center, float radius);
      RayCollision GetRayCollisionSphere(Ray ray, Vector3 center, float radius);
      RayCollision GetRayCollisionBox(Ray ray, BoundingBox box);
      RayCollision GetRayCollisionMesh(Ray ray, Mesh mesh, Matrix transform);
      RayCollision GetRayCollisionTriangle(Ray ray, Vector3 p1, Vector3 p2, Vector3 p3);
      RayCollision GetRayCollisionQuad(Ray ray, Vector3 p1, Vector3 p2, Vector3 p3, Vector3 p4);
typedef void (*AudioCallback)(void *bufferData, unsigned int frames);
      void InitAudioDevice(void);
      void CloseAudioDevice(void);
      _Bool IsAudioDeviceReady(void);
      void SetMasterVolume(float volume);
      float GetMasterVolume(void);
      Wave LoadWave(const char *fileName);
      Wave LoadWaveFromMemory(const char *fileType, const unsigned char *fileData, int dataSize);
      _Bool IsWaveValid(Wave wave);
      Sound LoadSound(const char *fileName);
      Sound LoadSoundFromWave(Wave wave);
      Sound LoadSoundAlias(Sound source);
      _Bool IsSoundValid(Sound sound);
      void UpdateSound(Sound sound, const void *data, int sampleCount);
      void UnloadWave(Wave wave);
      void UnloadSound(Sound sound);
      void UnloadSoundAlias(Sound alias);
      _Bool ExportWave(Wave wave, const char *fileName);
      _Bool ExportWaveAsCode(Wave wave, const char *fileName);
      void PlaySound(Sound sound);
      void StopSound(Sound sound);
      void PauseSound(Sound sound);
      void ResumeSound(Sound sound);
      _Bool IsSoundPlaying(Sound sound);
      void SetSoundVolume(Sound sound, float volume);
      void SetSoundPitch(Sound sound, float pitch);
      void SetSoundPan(Sound sound, float pan);
      Wave WaveCopy(Wave wave);
      void WaveCrop(Wave *wave, int initFrame, int finalFrame);
      void WaveFormat(Wave *wave, int sampleRate, int sampleSize, int channels);
      float *LoadWaveSamples(Wave wave);
      void UnloadWaveSamples(float *samples);
      Music LoadMusicStream(const char *fileName);
      Music LoadMusicStreamFromMemory(const char *fileType, const unsigned char *data, int dataSize);
      _Bool IsMusicValid(Music music);
      void UnloadMusicStream(Music music);
      void PlayMusicStream(Music music);
      _Bool IsMusicStreamPlaying(Music music);
      void UpdateMusicStream(Music music);
      void StopMusicStream(Music music);
      void PauseMusicStream(Music music);
      void ResumeMusicStream(Music music);
      void SeekMusicStream(Music music, float position);
      void SetMusicVolume(Music music, float volume);
      void SetMusicPitch(Music music, float pitch);
      void SetMusicPan(Music music, float pan);
      float GetMusicTimeLength(Music music);
      float GetMusicTimePlayed(Music music);
      AudioStream LoadAudioStream(unsigned int sampleRate, unsigned int sampleSize, unsigned int channels);
      _Bool IsAudioStreamValid(AudioStream stream);
      void UnloadAudioStream(AudioStream stream);
      void UpdateAudioStream(AudioStream stream, const void *data, int frameCount);
      _Bool IsAudioStreamProcessed(AudioStream stream);
      void PlayAudioStream(AudioStream stream);
      void PauseAudioStream(AudioStream stream);
      void ResumeAudioStream(AudioStream stream);
      _Bool IsAudioStreamPlaying(AudioStream stream);
      void StopAudioStream(AudioStream stream);
      void SetAudioStreamVolume(AudioStream stream, float volume);
      void SetAudioStreamPitch(AudioStream stream, float pitch);
      void SetAudioStreamPan(AudioStream stream, float pan);
      void SetAudioStreamBufferSizeDefault(int size);
      void SetAudioStreamCallback(AudioStream stream, AudioCallback callback);
      void AttachAudioStreamProcessor(AudioStream stream, AudioCallback processor);
      void DetachAudioStreamProcessor(AudioStream stream, AudioCallback processor);
      void AttachAudioMixedProcessor(AudioCallback processor);
      void DetachAudioMixedProcessor(AudioCallback processor);
typedef unsigned_short obs_t;
typedef __darwin_va_list va_list;

int renameat(int, const char *, int, const char *) __attribute__((availability(macosx,introduced=10.10)));
int renamex_np(const char *, const char *, unsigned int) __attribute__((availability(macosx,introduced=10.12))) __attribute__((availability(ios,introduced=10.0))) __attribute__((availability(tvos,introduced=10.0))) __attribute__((availability(watchos,introduced=3.0)));
int renameatx_np(int, const char *, int, const char *, unsigned int) __attribute__((availability(macosx,introduced=10.12))) __attribute__((availability(ios,introduced=10.0))) __attribute__((availability(tvos,introduced=10.0))) __attribute__((availability(watchos,introduced=3.0)));
int printf(const char * restrict, ...) __attribute__((__format__ (__printf__, 1, 2)));
typedef __darwin_off_t fpos_t;
struct __sbuf {
 unsigned char * _base;
 int _size;
};
struct __sFILEX;
typedef struct __sFILE {
 unsigned char * _p;
 int _r;
 int _w;
 short _flags;
 short _file;
 struct __sbuf _bf;
 int _lbfsize;
 void *_cookie;
 int (* _Nullable _close)(void *);
 int (* _Nullable _read) (void *, char *, int __n);
 fpos_t (* _Nullable _seek) (void *, fpos_t, int);
 int (* _Nullable _write)(void *, const char *, int __n);
 struct __sbuf _ub;
 struct __sFILEX *_extra;
 int _ur;
 unsigned char _ubuf[3];
 unsigned char _nbuf[1];
 struct __sbuf _lb;
 int _blksize;
 fpos_t _offset;
} FILE;
extern FILE *__stdinp __attribute__((__swift_attr__("nonisolated(unsafe)")));
extern FILE *__stdoutp __attribute__((__swift_attr__("nonisolated(unsafe)")));
extern FILE *__stderrp __attribute__((__swift_attr__("nonisolated(unsafe)")));
void clearerr(FILE *);
int fclose(FILE *);
int feof(FILE *);
int ferror(FILE *);
int fflush(FILE *);
int fgetc(FILE *);
int fgetpos(FILE * restrict, fpos_t *);
char * fgets(char * restrict , int __size, FILE *);
FILE *fopen(const char * restrict __filename, const char * restrict __mode) __asm("_" "fopen" );
int fprintf(FILE * restrict, const char * restrict, ...) __attribute__((__format__ (__printf__, 2, 3)));
int fputc(int, FILE *);
int fputs(const char * restrict, FILE * restrict) __asm("_" "fputs" );
size_t fread(void * restrict __ptr, size_t __size, size_t __nitems, FILE * restrict __stream);
FILE *freopen(const char * restrict, const char * restrict,
     FILE * restrict) __asm("_" "freopen" );
int fscanf(FILE * restrict, const char * restrict, ...) __attribute__((__format__ (__scanf__, 2, 3)));
int fseek(FILE *, long, int);
int fsetpos(FILE *, const fpos_t *);
long ftell(FILE *);
size_t fwrite(const void * restrict __ptr, size_t __size, size_t __nitems, FILE * restrict __stream) __asm("_" "fwrite" );
int getc(FILE *);
int getchar(void);
__attribute__((__deprecated__("This function is provided for compatibility reasons only.  Due to security concerns inherent in the design of gets(3), it is highly recommended that you use fgets(3) instead.")))
char * gets(char *) ;
void perror(const char *) __attribute__((__cold__));
int putc(int, FILE *);
int putchar(int);
int puts(const char *);
int remove(const char *);
int rename (const char *__old, const char *__new);
void rewind(FILE *);
int scanf(const char * restrict, ...) __attribute__((__format__ (__scanf__, 1, 2)));
void setbuf(FILE * restrict, char * restrict );
int setvbuf(FILE * restrict, char * restrict , int, size_t __size);
__attribute__((__availability__(swift, unavailable, message="Use snprintf instead.")))
__attribute__((__deprecated__("This function is provided for compatibility reasons only.  Due to security concerns inherent in the design of sprintf(3), it is highly recommended that you use snprintf(3) instead.")))
int sprintf(char * restrict , const char * restrict, ...) __attribute__((__format__ (__printf__, 2, 3))) ;
int sscanf(const char * restrict, const char * restrict, ...) __attribute__((__format__ (__scanf__, 2, 3)));
FILE *tmpfile(void);
__attribute__((__availability__(swift, unavailable, message="Use mkstemp(3) instead.")))
__attribute__((__deprecated__("This function is provided for compatibility reasons only.  Due to security concerns inherent in the design of tmpnam(3), it is highly recommended that you use mkstemp(3) instead.")))
char * tmpnam(char *);
int ungetc(int, FILE *);
int vfprintf(FILE * restrict, const char * restrict, va_list) __attribute__((__format__ (__printf__, 2, 0)));
int vprintf(const char * restrict, va_list) __attribute__((__format__ (__printf__, 1, 0)));
__attribute__((__availability__(swift, unavailable, message="Use vsnprintf instead.")))
__attribute__((__deprecated__("This function is provided for compatibility reasons only.  Due to security concerns inherent in the design of sprintf(3), it is highly recommended that you use vsnprintf(3) instead.")))
int vsprintf(char * restrict , const char * restrict, va_list) __attribute__((__format__ (__printf__, 2, 0))) ;
FILE *fdopen(int, const char *) __asm("_" "fdopen" );
int fileno(FILE *);
int pclose(FILE *) __attribute__((__availability__(swift, unavailable, message="Use posix_spawn APIs or NSTask instead. (On iOS, process spawning is unavailable.)")));
FILE *popen(const char *, const char *) __asm("_" "popen" ) __attribute__((__availability__(swift, unavailable, message="Use posix_spawn APIs or NSTask instead. (On iOS, process spawning is unavailable.)")));
int __srget(FILE *);
int __svfscanf(FILE *, const char *, va_list) __attribute__((__format__ (__scanf__, 2, 0)));
int __swbuf(int, FILE *);
inline __attribute__ ((__always_inline__)) int __sputc(int _c, FILE *_p) {
 if (--_p->_w >= 0 || (_p->_w >= _p->_lbfsize && (char)_c != '\n'))
  return (*_p->_p++ = _c);
 else
  return (__swbuf(_c, _p));
}
void flockfile(FILE *);
int ftrylockfile(FILE *);
void funlockfile(FILE *);
int getc_unlocked(FILE *);
int getchar_unlocked(void);
int putc_unlocked(int, FILE *);
int putchar_unlocked(int);
int getw(FILE *);
int putw(int, FILE *);
__attribute__((__availability__(swift, unavailable, message="Use mkstemp(3) instead.")))
__attribute__((__deprecated__("This function is provided for compatibility reasons only.  Due to security concerns inherent in the design of tempnam(3), it is highly recommended that you use mkstemp(3) instead.")))
char * tempnam(const char *__dir, const char *__prefix) __asm("_" "tempnam" );
int fseeko(FILE * __stream, off_t __offset, int __whence);
off_t ftello(FILE * __stream);
int snprintf(char * restrict __str, size_t __size, const char * restrict __format, ...) __attribute__((__format__ (__printf__, 3, 4)));
int vfscanf(FILE * restrict __stream, const char * restrict __format, va_list) __attribute__((__format__ (__scanf__, 2, 0)));
int vscanf(const char * restrict __format, va_list) __attribute__((__format__ (__scanf__, 1, 0)));
int vsnprintf(char * restrict __str, size_t __size, const char * restrict __format, va_list) __attribute__((__format__ (__printf__, 3, 0)));
int vsscanf(const char * restrict __str, const char * restrict __format, va_list) __attribute__((__format__ (__scanf__, 2, 0)));
int dprintf(int, const char * restrict, ...) __attribute__((__format__ (__printf__, 2, 3))) __attribute__((availability(macosx,introduced=10.7)));
int vdprintf(int, const char * restrict, va_list) __attribute__((__format__ (__printf__, 2, 0))) __attribute__((availability(macosx,introduced=10.7)));
ssize_t getdelim(char * *restrict __linep, size_t * restrict __linecapp, int __delimiter, FILE * restrict __stream) __attribute__((availability(macosx,introduced=10.7)));
ssize_t getline(char * *restrict __linep, size_t * restrict __linecapp, FILE * restrict __stream) __attribute__((availability(macosx,introduced=10.7)));
FILE *fmemopen(void * restrict __buf , size_t __size, const char * restrict __mode) __attribute__((availability(macos,introduced=10.13))) __attribute__((availability(ios,introduced=11.0))) __attribute__((availability(tvos,introduced=11.0))) __attribute__((availability(watchos,introduced=4.0)));
FILE *open_memstream(char * *__bufp, size_t *__sizep) __attribute__((availability(macos,introduced=10.13))) __attribute__((availability(ios,introduced=11.0))) __attribute__((availability(tvos,introduced=11.0))) __attribute__((availability(watchos,introduced=4.0)));
extern const int sys_nerr;
extern const char *const sys_errlist[];
int asprintf(char * *restrict, const char * restrict, ...) __attribute__((__format__ (__printf__, 2, 3)));
char * ctermid_r(char *);
char * fgetln(FILE *, size_t *__len);
const char *fmtcheck(const char *, const char *) __attribute__((format_arg(2)));
int fpurge(FILE *);
void setbuffer(FILE *, char *, int __size);
int setlinebuf(FILE *);
int vasprintf(char * *restrict, const char * restrict, va_list) __attribute__((__format__ (__printf__, 2, 0)));
FILE *funopen(const void *,
     int (* _Nullable)(void *, char *, int __n),
     int (* _Nullable)(void *, const char *, int __n),
     fpos_t (* _Nullable)(void *, fpos_t, int),
     int (* _Nullable)(void *));
extern int __snprintf_chk (char * restrict , size_t __maxlen, int, size_t,
     const char * restrict, ...);
extern int __vsnprintf_chk (char * restrict , size_t __maxlen, int, size_t,
     const char * restrict, va_list);
extern int __sprintf_chk (char * restrict , int, size_t,
     const char * restrict, ...);
extern int __vsprintf_chk (char * restrict , int, size_t,
     const char * restrict, va_list);
void *
  memchr(const void * __s, int __c, size_t __n);
int memcmp(const void * __s1, const void * __s2,
  size_t __n);
void *
  memcpy(void * __dst, const void * __src,
  size_t __n);
void *
  memmove(void * __dst,
  const void * __src, size_t __len);
void *
  memset(void * __b, int __c, size_t __len);
char *
  strcat(char * __s1, const char *__s2)
                                  ;
char * strchr(const char *__s, int __c);
int strcmp(const char *__s1, const char *__s2);
int strcoll(const char *__s1, const char *__s2);
char *
  strcpy(char * __dst, const char *__src)
                                  ;
size_t strcspn(const char *__s, const char *__charset);
char * strerror(int __errnum) __asm("_" "strerror" );
size_t strlen(const char *__s);
char *
  strncat(char * __s1,
  const char * __s2, size_t __n)
                                  ;
int strncmp(const char * __s1,
  const char * __s2, size_t __n);
char *
  strncpy(char * __dst,
        const char * __src, size_t __n)
                                        ;
char * strpbrk(const char *__s, const char *__charset);
char * strrchr(const char *__s, int __c);
size_t strspn(const char *__s, const char *__charset);
char * strstr(const char *__big, const char *__little);
char * strtok(char * __str, const char *__sep);
size_t strxfrm(char * __s1, const char *__s2, size_t __n);
char *
        strtok_r(char * __str, const char *__sep,
        char * *__lasts);
int strerror_r(int __errnum, char * __strerrbuf,
        size_t __buflen);
char * strdup(const char *__s1);
void *
        memccpy(void * __dst, const void * __src,
        int __c, size_t __n);
char *
        stpcpy(char * __dst, const char *__src) ;
char *
        stpncpy(char * __dst,
        const char * __src, size_t __n)
        __attribute__((availability(macosx,introduced=10.7)))
                                        ;
char * strndup(const char * __s1, size_t __n) __attribute__((availability(macosx,introduced=10.7)));
size_t strnlen(const char * __s1, size_t __n) __attribute__((availability(macosx,introduced=10.7)));
char * strsignal(int __sig);
typedef __darwin_size_t rsize_t;
typedef int errno_t;
errno_t memset_s(void * __s, rsize_t __smax, int __c, rsize_t __n) __attribute__((availability(macosx,introduced=10.9)));
void *
        memmem(const void * __big, size_t __big_len,
        const void * __little, size_t __little_len) __attribute__((availability(macosx,introduced=10.7)));
void memset_pattern4(void * __b, const void * __pattern4, size_t __len) __attribute__((availability(macosx,introduced=10.5)));
void memset_pattern8(void * __b, const void * __pattern8, size_t __len) __attribute__((availability(macosx,introduced=10.5)));
void memset_pattern16(void * __b, const void * __pattern16, size_t __len) __attribute__((availability(macosx,introduced=10.5)));
char *
        strcasestr(const char *__big, const char *__little);
__attribute__((availability(macosx,introduced=15.4))) __attribute__((availability(ios,introduced=18.4)))
__attribute__((availability(tvos,introduced=18.4))) __attribute__((availability(watchos,introduced=11.4)))
char *
        strchrnul(const char *__s, int __c);
char *
        strnstr(const char * __big, const char *__little, size_t __len);
size_t strlcat(char * __dst, const char *__source, size_t __size);
size_t strlcpy(char * __dst, const char *__source, size_t __size);
void strmode(int __mode, char * __bp);
char *
        strsep(char * *__stringp, const char *__delim);
void swab(const void * restrict, void * restrict, ssize_t __len);
__attribute__((availability(macosx,introduced=10.12.1))) __attribute__((availability(ios,introduced=10.1)))
__attribute__((availability(tvos,introduced=10.0.1))) __attribute__((availability(watchos,introduced=3.1)))
int timingsafe_bcmp(const void * __b1, const void * __b2, size_t __len);
__attribute__((availability(macosx,introduced=11.0))) __attribute__((availability(ios,introduced=14.0)))
__attribute__((availability(tvos,introduced=14.0))) __attribute__((availability(watchos,introduced=7.0)))
int strsignal_r(int __sig, char * __strsignalbuf, size_t __buflen);
int bcmp(const void *, const void *, size_t __n) ;
void bcopy(const void *, void *, size_t __n) ;
void bzero(void *, size_t __n) ;
char * index(const char *, int) ;
char * rindex(const char *, int) ;
int ffs(int);
int strcasecmp(const char *, const char *);
int strncasecmp(const char *, const char *, size_t);
int ffsl(long) __attribute__((availability(macosx,introduced=10.5)));
int ffsll(long long) __attribute__((availability(macosx,introduced=10.9)));
int fls(int) __attribute__((availability(macosx,introduced=10.5)));
int flsl(long) __attribute__((availability(macosx,introduced=10.5)));
int flsll(long long) __attribute__((availability(macosx,introduced=10.9)));

typedef __darwin_wint_t wint_t;
typedef struct {
 __darwin_rune_t __min;
 __darwin_rune_t __max;
 __darwin_rune_t __map;
 __uint32_t * __types;
} _RuneEntry;
typedef struct {
 int __nranges;
 _RuneEntry * __ranges;
} _RuneRange;
typedef struct {
 char __name[14];
 __uint32_t __mask;
} _RuneCharClass;
typedef struct {
 char __magic[8];
 char __encoding[32];
 __darwin_rune_t (*__sgetrune)(const char * __string, __darwin_size_t __n, char const * *);
 int (*__sputrune)(__darwin_rune_t, char * __string, __darwin_size_t __n, char * *);
 __darwin_rune_t __invalid_rune;
 __uint32_t __runetype[(1 <<8 )];
 __darwin_rune_t __maplower[(1 <<8 )];
 __darwin_rune_t __mapupper[(1 <<8 )];
 _RuneRange __runetype_ext;
 _RuneRange __maplower_ext;
 _RuneRange __mapupper_ext;
 void * __variable;
 int __variable_len;
 int __ncharclasses;
 _RuneCharClass * __charclasses;
} _RuneLocale;
extern _RuneLocale _DefaultRuneLocale;
extern _RuneLocale *_CurrentRuneLocale;
unsigned long ___runetype(__darwin_ct_rune_t);
__darwin_ct_rune_t ___tolower(__darwin_ct_rune_t);
__darwin_ct_rune_t ___toupper(__darwin_ct_rune_t);
inline int
isascii(int _c)
{
 return ((_c & ~0x7F) == 0);
}
int __maskrune(__darwin_ct_rune_t, unsigned long);
inline int
__istype(__darwin_ct_rune_t _c, unsigned long _f)
{
 return (isascii(_c) ? !!(_DefaultRuneLocale.__runetype[_c] & _f)
  : !!__maskrune(_c, _f));
}
inline __darwin_ct_rune_t
__isctype(__darwin_ct_rune_t _c, unsigned long _f)
{
 return (_c < 0 || _c >= (1 <<8 )) ? 0 :
  !!(_DefaultRuneLocale.__runetype[_c] & _f);
}
__darwin_ct_rune_t __toupper(__darwin_ct_rune_t);
__darwin_ct_rune_t __tolower(__darwin_ct_rune_t);
inline int
__wcwidth(__darwin_ct_rune_t _c)
{
 unsigned int _x;
 if (_c == 0)
  return (0);
 _x = (unsigned int)__maskrune(_c, 0xe0000000L|0x00040000L);
 if ((_x & 0xe0000000L) != 0)
  return ((_x & 0xe0000000L) >> 30);
 return ((_x & 0x00040000L) != 0 ? 1 : -1);
}
inline int
isalnum(int _c)
{
 return (__istype(_c, 0x00000100L|0x00000400L));
}
inline int
isalpha(int _c)
{
 return (__istype(_c, 0x00000100L));
}
inline int
isblank(int _c)
{
 return (__istype(_c, 0x00020000L));
}
inline int
iscntrl(int _c)
{
 return (__istype(_c, 0x00000200L));
}
inline int
isdigit(int _c)
{
 return (__isctype(_c, 0x00000400L));
}
inline int
isgraph(int _c)
{
 return (__istype(_c, 0x00000800L));
}
inline int
islower(int _c)
{
 return (__istype(_c, 0x00001000L));
}
inline int
isprint(int _c)
{
 return (__istype(_c, 0x00040000L));
}
inline int
ispunct(int _c)
{
 return (__istype(_c, 0x00002000L));
}
inline int
isspace(int _c)
{
 return (__istype(_c, 0x00004000L));
}
inline int
isupper(int _c)
{
 return (__istype(_c, 0x00008000L));
}
inline int
isxdigit(int _c)
{
 return (__isctype(_c, 0x00010000L));
}
inline int
toascii(int _c)
{
 return (_c & 0x7F);
}
inline int
tolower(int _c)
{
        return (__tolower(_c));
}
inline int
toupper(int _c)
{
        return (__toupper(_c));
}
inline int
digittoint(int _c)
{
 return (__maskrune(_c, 0x0F));
}
inline int
ishexnumber(int _c)
{
 return (__istype(_c, 0x00010000L));
}
inline int
isideogram(int _c)
{
 return (__istype(_c, 0x00080000L));
}
inline int
isnumber(int _c)
{
 return (__istype(_c, 0x00000400L));
}
inline int
isphonogram(int _c)
{
 return (__istype(_c, 0x00200000L));
}
inline int
isrune(int _c)
{
 return (__istype(_c, 0xFFFFFFF0L));
}
inline int
isspecial(int _c)
{
 return (__istype(_c, 0x00100000L));
}
extern int * __error(void);
typedef struct {
    char key[128];
    char* str;
    double value;
    double* values;
    int len;
} DictItem;
typedef struct {
    char* name;
    DictItem* items;
    int size;
    int cap;
} Dict;
static inline char* dict_strdup(const char* s) {
    size_t n = strlen(s) + 1;
    char* out = (char*)malloc(n);
    if (!out) {
        perror("malloc");
        exit(1);
    }
    __builtin___memcpy_chk (out, s, n, __builtin_object_size (out, 0));
    return out;
}
static inline DictItem* dict_find(Dict* dict, const char* key) {
    for (int i = 0; i < dict->size; i++) {
        if (strcmp(dict->items[i].key, key) == 0) {
            return &dict->items[i];
        }
    }
    return ((void *)0);
}
static inline void dict_reserve(Dict* dict, int cap) {
    if (cap <= dict->cap) {
        return;
    }
    dict->items = (DictItem*)realloc(dict->items, cap * sizeof(DictItem));
    if (!dict->items) {
        perror("realloc");
        exit(1);
    }
    __builtin___memset_chk (dict->items + dict->cap, 0, (cap - dict->cap) * sizeof(DictItem), __builtin_object_size (dict->items + dict->cap, 0));
    dict->cap = cap;
}
static inline DictItem* dict_insert(Dict* dict, const char* key) {
    if (strlen(key) >= 128) {
        fprintf(__stderrp, "dict key too long: %s\n", key);
        exit(1);
    }
    if (dict->size == dict->cap) {
        dict_reserve(dict, dict->cap ? 2 * dict->cap : 8);
    }
    DictItem* item = &dict->items[dict->size++];
    __builtin___memset_chk (item, 0, sizeof(*item), __builtin_object_size (item, 0));
    __builtin___snprintf_chk (item->key, sizeof(item->key), 0, __builtin_object_size (item->key, 2 > 1 ? 1 : 0), "%s", key);
    return item;
}
static inline DictItem* dict_item(Dict* dict, const char* key) {
    DictItem* item = dict_find(dict, key);
    if (item) {
        return item;
    }
    return dict_insert(dict, key);
}
static inline void dict_item_clear(DictItem* item) {
    free(item->str);
    free(item->values);
    item->str = ((void *)0);
    item->values = ((void *)0);
    item->len = 0;
}
static inline double dict_get(Dict* dict, const char* key) {
    DictItem* item = dict_find(dict, key);
    if (!item) {
        fprintf(__stderrp, "missing key [%s] %s\n", dict->name ? dict->name : "?", key);
        exit(1);
    }
    return item->value;
}
static inline DictItem* dict_set(Dict* dict, const char* key, double value) {
    DictItem* item = dict_item(dict, key);
    dict_item_clear(item);
    item->value = value;
    return item;
}
static inline const char* dict_get_str(Dict* dict, const char* key) {
    DictItem* item = dict_find(dict, key);
    if (!item || !item->str) {
        fprintf(__stderrp, "missing string [%s] %s\n", dict->name ? dict->name : "?", key);
        exit(1);
    }
    return item->str;
}
static inline DictItem* dict_set_str(Dict* dict, const char* key, const char* value) {
    DictItem* item = dict_item(dict, key);
    dict_item_clear(item);
    item->str = dict_strdup(value);
    return item;
}
static inline void dict_copy(Dict* dst, Dict* src) {
    __builtin___memset_chk (dst, 0, sizeof(*dst), __builtin_object_size (dst, 0));
    if (src->name) {
        dst->name = dict_strdup(src->name);
    }
    if (src->size) {
        dst->cap = src->size;
        dst->items = (DictItem*)calloc((size_t)dst->cap, sizeof(DictItem));
        if (!dst->items) {
            perror("calloc");
            exit(1);
        }
    }
    for (int i = 0; i < src->size; i++) {
        DictItem* s = &src->items[i];
        DictItem* d = dict_insert(dst, s->key);
        d->value = s->value;
        d->len = s->len;
        if (s->str) {
            d->str = dict_strdup(s->str);
        }
        if (s->values) {
            d->values = (double*)calloc((size_t)s->len, sizeof(double));
            if (!d->values) {
                perror("calloc");
                exit(1);
            }
            __builtin___memcpy_chk (d->values, s->values, (size_t)s->len * sizeof(double), __builtin_object_size (d->values, 0));
        }
    }
}
static inline void dict_clear(Dict* dict) {
    for (int i = 0; i < dict->size; i++) {
        dict_item_clear(&dict->items[i]);
    }
    free(dict->name);
    free(dict->items);
    __builtin___memset_chk (dict, 0, sizeof(*dict), __builtin_object_size (dict, 0));
}
typedef struct {
    Dict* sections;
    int num_sections;
} Ini;
static char* puf_ini_trim(char* s) {
    while (isspace((unsigned char)*s)) {
        s++;
    }
    char* e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) {
        *--e = 0;
    }
    return s;
}
static int puf_ini_streq_ci(const char* a, const char* b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a++) != tolower((unsigned char)*b++)) {
            return 0;
        }
    }
    return *a == *b;
}
static void puf_ini_strip_comment(char* s) {
    char* prev = ((void *)0);
    char quote = 0;
    for (; *s; s++) {
        if ((*s == '\'' || *s == '"') && (!prev || *prev != '\\')) {
            quote = quote == *s ? 0 : quote ? quote : *s;
        } else if ((*s == '#' || *s == ';') && !quote) {
            *s = 0;
            return;
        }
        prev = s;
    }
}
static void puf_ini_strip_quotes(char* s) {
    size_t n = strlen(s);
    if (n < 2) {
        return;
    }
    if ((s[0] == '\'' && s[n - 1] == '\'') ||
            (s[0] == '"' && s[n - 1] == '"')) {
        __builtin___memmove_chk (s, s + 1, n - 2, __builtin_object_size (s, 0));
        s[n - 2] = 0;
    }
}
static int puf_ini_read_line(FILE* fp, char** line, int* cap) {
    int n = 0;
    while (1) {
        int c = fgetc(fp);
        if (c == (-1) && n == 0) {
            return 0;
        }
        if (n + 1 >= *cap) {
            *cap = *cap ? 2 * *cap : 256;
            *line = (char*)realloc(*line, (size_t)*cap);
            if (!*line) {
                perror("realloc");
                exit(1);
            }
        }
        if (c == (-1) || c == '\n') {
            (*line)[n] = 0;
            return 1;
        }
        (*line)[n++] = (char)c;
    }
}
static int puf_ini_parse_val(const char* raw, double* out) {
    if (puf_ini_streq_ci(raw, "true")) {
        *out = 1.0;
        return 1;
    }
    if (puf_ini_streq_ci(raw, "false")) {
        *out = 0.0;
        return 1;
    }
    char buf[256];
    size_t j = 0;
    for (size_t i = 0; raw[i] && j + 1 < sizeof(buf); i++) {
        if (raw[i] != '_' && !isspace((unsigned char)raw[i])) {
            buf[j++] = raw[i];
        }
    }
    buf[j] = 0;
    char* end = ((void *)0);
    double v = strtod(buf, &end);
    if (!buf[0] || !end || *end) {
        return 0;
    }
    *out = v;
    return 1;
}
static int puf_ini_parse_list(const char* raw, double** out, int* len) {
    int cap = 1;
    for (const char* p = raw; *p; p++) {
        if (*p == ',') {
            cap++;
        }
    }
    double* values = (double*)calloc(cap, sizeof(double));
    if (!values) {
        perror("calloc");
        exit(1);
    }
    int n = 0;
    const char* p = raw;
    while (*p) {
        while (isspace((unsigned char)*p)) {
            p++;
        }
        if (!*p) {
            break;
        }
        char* end = ((void *)0);
        values[n++] = strtod(p, &end);
        if (end == p) {
            free(values);
            return 0;
        }
        p = end;
        while (isspace((unsigned char)*p)) {
            p++;
        }
        if (*p == ',') {
            p++;
        } else if (*p) {
            free(values);
            return 0;
        }
    }
    if (n == 0) {
        free(values);
        return 0;
    }
    *out = values;
    *len = n;
    return 1;
}
static Dict* puf_ini_section(Ini* ini, const char* name, int add) {
    for (int i = 0; i < ini->num_sections; i++) {
        if (strcmp(ini->sections[i].name, name) == 0) {
            return &ini->sections[i];
        }
    }
    if (!add) {
        fprintf(__stderrp, "config error: missing section [%s]\n", name);
        exit(1);
    }
    ini->sections = (Dict*)realloc(ini->sections,
        (ini->num_sections + 1) * sizeof(Dict));
    if (!ini->sections) {
        perror("realloc");
        exit(1);
    }
    Dict* dict = &ini->sections[ini->num_sections++];
    __builtin___memset_chk (dict, 0, sizeof(*dict), __builtin_object_size (dict, 0));
    dict->name = dict_strdup(name);
    return dict;
}
static void puf_ini_parse_item(DictItem* item, const char* raw) {
    double value = 0;
    double* values = ((void *)0);
    int len = 0;
    if (puf_ini_parse_val(raw, &value)) {
        item->value = value;
    }
    if (strchr(raw, ',') && puf_ini_parse_list(raw, &values, &len)) {
        item->values = values;
        item->len = len;
        item->value = values[0];
    }
}
static DictItem* puf_ini_set(Dict* dict, const char* key, const char* raw) {
    DictItem* item = dict_set_str(dict, key, raw);
    puf_ini_parse_item(item, raw);
    return item;
}
static inline double puf_ini_get(Ini* ini, const char* section, const char* key) {
    return dict_get(puf_ini_section(ini, section, 0), key);
}
static inline const char* puf_ini_get_str(Ini* ini, const char* section,
        const char* key) {
    return dict_get_str(puf_ini_section(ini, section, 0), key);
}
static inline int puf_ini_get_list(Ini* ini, const char* section,
        const char* key, double* out, int max) {
    DictItem* item = dict_find(puf_ini_section(ini, section, 0), key);
    if (!item) {
        return 0;
    }
    int n = item->len ? item->len : 1;
    if (n > max) {
        fprintf(__stderrp, "config error: [%s] %s has %d values, max %d\n",
            section, key, n, max);
        exit(1);
    }
    for (int i = 0; i < n; i++) {
        out[i] = item->len ? item->values[i] : item->value;
    }
    return n;
}
static inline void puf_ini_put(Ini* ini, const char* full_key, const char* raw) {
    const char* split = strrchr(full_key, '.');
    if (!split) {
        fprintf(__stderrp, "expected section.key, got %s\n", full_key);
        exit(1);
    }
    char section[128];
    char key[128];
    __builtin___snprintf_chk (section, sizeof(section), 0, __builtin_object_size (section, 2 > 1 ? 1 : 0), "%.*s", (int)(split - full_key), full_key);
    __builtin___snprintf_chk (key, sizeof(key), 0, __builtin_object_size (key, 2 > 1 ? 1 : 0), "%s", split + 1);
    Dict* dict = puf_ini_section(ini, section, 0);
    if (!dict_find(dict, key)) {
        fprintf(__stderrp, "missing key [%s] %s\n", section, key);
        exit(1);
    }
    puf_ini_set(dict, key, raw);
}
static inline void puf_ini_apply_arg(Ini* ini, const char* default_section,
        const char* arg, int idx) {
    if (arg[0] != '-' || arg[1] != '-') {
        fprintf(__stderrp, "unexpected argument '%s'\n", arg);
        exit(1);
    }
    char tmp[2048];
    if (strlen(arg) >= sizeof(tmp)) {
        fprintf(__stderrp, "argv:%d: argument too long\n", idx);
        exit(1);
    }
    __builtin___snprintf_chk (tmp, sizeof(tmp), 0, __builtin_object_size (tmp, 2 > 1 ? 1 : 0), "%s", arg);
    char* s = tmp;
    while (*s == '-') {
        s++;
    }
    char* eq = strchr(s, '=');
    const char* value = "true";
    if (eq) {
        *eq = 0;
        value = eq + 1;
    }
    for (char* p = s; *p; p++) {
        if (*p == '-') {
            *p = '_';
        }
    }
    if (!*s) {
        fprintf(__stderrp, "argv:%d: empty key\n", idx);
        exit(1);
    }
    char full_key[4096];
    if (strchr(s, '.')) {
        __builtin___snprintf_chk (full_key, sizeof(full_key), 0, __builtin_object_size (full_key, 2 > 1 ? 1 : 0), "%s", s);
    } else {
        __builtin___snprintf_chk (full_key, sizeof(full_key), 0, __builtin_object_size (full_key, 2 > 1 ? 1 : 0), "%s.%s", default_section, s);
    }
    puf_ini_put(ini, full_key, value);
}
static void puf_ini_load_file(Ini* ini, const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) {
        fprintf(__stderrp, "could not open %s: %s\n", path, strerror((*__error())));
        exit(1);
    }
    Dict* section = ((void *)0);
    char* line = ((void *)0);
    int cap = 0;
    for (int n = 1; puf_ini_read_line(fp, &line, &cap); n++) {
        puf_ini_strip_comment(line);
        char* s = puf_ini_trim(line);
        if (!*s) {
            continue;
        }
        size_t len = strlen(s);
        if (s[0] == '[' && len >= 3 && s[len - 1] == ']') {
            s[len - 1] = 0;
            section = puf_ini_section(ini, puf_ini_trim(s + 1), 1);
            continue;
        }
        if (!section) {
            fprintf(__stderrp, "%s:%d: expected section before key=value\n", path, n);
            exit(1);
        }
        char* eq = strchr(s, '=');
        if (!eq) {
            fprintf(__stderrp, "%s:%d: expected key=value\n", path, n);
            exit(1);
        }
        *eq = 0;
        char* key = puf_ini_trim(s);
        char* val = puf_ini_trim(eq + 1);
        puf_ini_strip_quotes(val);
        if (!*key) {
            fprintf(__stderrp, "%s:%d: empty key\n", path, n);
            exit(1);
        }
        puf_ini_set(section, key, val);
    }
    free(line);
    fclose(fp);
}
static inline void puf_ini_load_env(Ini* ini, const char* env_name,
        int argc, char** argv) {
    puf_ini_load_file(ini, "config/default.ini");
    if (strcmp(env_name, "default") != 0) {
        char path[1024];
        __builtin___snprintf_chk (path, sizeof(path), 0, __builtin_object_size (path, 2 > 1 ? 1 : 0), "config/%s.ini", env_name);
        puf_ini_load_file(ini, path);
    }
    puf_ini_put(ini, "base.env_name", env_name);
    for (int i = 0; i < argc; i++) {
        puf_ini_apply_arg(ini, "base", argv[i], i);
    }
}
static inline void puf_ini_write(FILE* fp, Ini* ini) {
    for (int s = 0; s < ini->num_sections; s++) {
        Dict* dict = &ini->sections[s];
        fprintf(fp, "\n[%s]\n", dict->name);
        for (int i = 0; i < dict->size; i++) {
            DictItem* item = &dict->items[i];
            fprintf(fp, "%s = ", item->key);
            if (item->len > 0) {
                for (int j = 0; j < item->len; j++) {
                    fprintf(fp, "%s%.17g", j ? "," : "", item->values[j]);
                }
            } else if (item->str) {
                fprintf(fp, "%s", item->str);
            } else {
                fprintf(fp, "%.17g", item->value);
            }
            fputc('\n', fp);
        }
    }
}
static inline void puf_ini_free(Ini* ini) {
    for (int i = 0; i < ini->num_sections; i++) {
        dict_clear(&ini->sections[i]);
    }
    free(ini->sections);
    __builtin___memset_chk (ini, 0, sizeof(*ini), __builtin_object_size (ini, 0));
}
static void puf_web_vsync(void) {
}
typedef struct Env Env;
typedef struct Log Log;
typedef struct Agent {
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    int policy;
} Agent;
void puf_init(Env* env, Dict* kwargs);
void puf_reset(Env* env);
void puf_step(Env* env);
void puf_render(Env* env);
void puf_close(Env* env);
void puf_log(Log* log, Dict* out);
static inline void puf_set_bot_policy(Env* env, int bot_policy) {
}
typedef uint16_t bf16;
static inline bf16 f32_to_bf16(float f) {
    uint32_t bits;
    __builtin___memcpy_chk (&bits, &f, 4, __builtin_object_size (&bits, 0));
    return (uint16_t)(bits >> 16);
}
static inline float bf16_to_f32(bf16 b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    __builtin___memcpy_chk (&f, &bits, 4, __builtin_object_size (&f, 0));
    return f;
}
typedef Env Breakout;
struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
};
typedef struct Client {
    float width;
    float height;
    float paddle_width;
    float paddle_height;
    float ball_width;
    float ball_height;
    Texture2D ball;
} Client;
struct Env {
    Client* client;
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    int score;
    float paddle_x;
    float paddle_y;
    float ball_x;
    float ball_y;
    float ball_vx;
    float ball_vy;
    float* brick_x;
    float* brick_y;
    float* brick_states;
    int balls_fired;
    float initial_paddle_width;
    float paddle_width;
    float paddle_height;
    float paddle_speed;
    float ball_speed;
    float initial_ball_speed;
    float max_ball_speed;
    int hits;
    int width;
    int height;
    int num_bricks;
    int brick_rows;
    int brick_cols;
    int ball_width;
    int ball_height;
    int brick_width;
    int brick_height;
    int num_balls;
    int max_score;
    int half_max_score;
    int tick;
    int frameskip;
    unsigned char hit_brick;
    int continuous;
    unsigned int rng;
};
void init(Breakout* env);
void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->frameskip = dict_get(kwargs, "frameskip");
    env->width = dict_get(kwargs, "width");
    env->height = dict_get(kwargs, "height");
    env->initial_paddle_width = dict_get(kwargs, "paddle_width");
    env->paddle_height = dict_get(kwargs, "paddle_height");
    env->ball_width = dict_get(kwargs, "ball_width");
    env->ball_height = dict_get(kwargs, "ball_height");
    env->brick_width = dict_get(kwargs, "brick_width");
    env->brick_height = dict_get(kwargs, "brick_height");
    env->brick_rows = dict_get(kwargs, "brick_rows");
    env->brick_cols = dict_get(kwargs, "brick_cols");
    env->initial_ball_speed = dict_get(kwargs, "initial_ball_speed");
    env->max_ball_speed = dict_get(kwargs, "max_ball_speed");
    env->paddle_speed = dict_get(kwargs, "paddle_speed");
    env->continuous = dict_get(kwargs, "continuous");
    env->agents[0].policy = 0;
    init(env);
}
void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
}
typedef struct CollisionInfo CollisionInfo;
struct CollisionInfo {
    float t;
    float overlap;
    float x;
    float y;
    float vx;
    float vy;
    int brick_index;
};
void generate_brick_positions(Breakout* env) {
    env->half_max_score=0;
    for (int row = 0; row < env->brick_rows; row++) {
        for (int col = 0; col < env->brick_cols; col++) {
            int idx = row * env->brick_cols + col;
            env->brick_x[idx] = col*env->brick_width;
            env->brick_y[idx] = row*env->brick_height + 50;
            env->half_max_score += 7 - 3 * (idx / env->brick_cols / 2);
        }
    }
    env->max_score=2*env->half_max_score;
}
void init(Breakout* env) {
    env->tick = 0;
    env->num_bricks = env->brick_rows * env->brick_cols;
    (__builtin_expect(!(env->num_bricks > 0), 0) ? __assert_rtn(__func__, "breakout.h", 163, "env->num_bricks > 0") : (void)0);
    env->brick_x = (float*)calloc(env->num_bricks, sizeof(float));
    env->brick_y = (float*)calloc(env->num_bricks, sizeof(float));
    env->brick_states = (float*)calloc(env->num_bricks, sizeof(float));
    env->num_balls = -1;
    generate_brick_positions(env);
}
void puf_close(Breakout* env) {
    free(env->brick_x);
    free(env->brick_y);
    free(env->brick_states);
}
void add_log(Breakout* env) {
    env->log.episode_length += env->tick;
    env->log.episode_return += env->score;
    env->log.score += env->score;
    env->log.perf += env->score / (float)env->max_score;
    env->log.n += 1;
}
void compute_observations(Breakout* env) {
    obs_t* obs = env->agents[0].observations;
    obs[0] = env->paddle_x / env->width;
    obs[1] = env->paddle_y / env->height;
    obs[2] = env->ball_x / env->width;
    obs[3] = env->ball_y / env->height;
    obs[4] = env->ball_vx / 512.0f;
    obs[5] = env->ball_vy / 512.0f;
    obs[6] = env->balls_fired / 5.0f;
    obs[7] = env->score / 864.0f;
    obs[8] = env->num_balls / 5.0f;
    obs[9] = env->paddle_width / (2.0f * 31);
    for (int i = 0; i < env->num_bricks; i++) {
        obs[10 + i] = env->brick_states[i];
    }
}
static inline _Bool calc_vline_collision(float xw, float yw, float hw, float x,
        float y, float vx, float vy, float h, CollisionInfo* col) {
    float t_new = (xw - x) / vx;
    float topmost = fminf(yw + hw, y + h + vy * t_new);
    float botmost = fmaxf(yw, y + vy * t_new);
    float overlap_new = topmost - botmost;
    if (overlap_new > 0.0f && t_new > 0.0f && t_new <= 1.0f &&
        (t_new < col->t || (t_new == col->t && overlap_new > col->overlap))) {
        col->t = t_new;
        col->overlap = overlap_new;
        col->x = xw;
        col->y = y + vy * t_new;
        col->vx = -vx;
        col->vy = vy;
        return 1;
    }
    return 0;
}
static inline _Bool calc_hline_collision(float xw, float yw, float ww,
        float x, float y, float vx, float vy, float w, CollisionInfo* col) {
    float t_new = (yw - y) / vy;
    float rightmost = fminf(xw + ww, x + w + vx * t_new);
    float leftmost = fmaxf(xw, x + vx * t_new);
    float overlap_new = rightmost - leftmost;
    if (overlap_new > 0.0f && t_new > 0.0f && t_new <= 1.0f &&
        (t_new < col->t || (t_new == col->t && overlap_new > col->overlap))) {
        col->t = t_new;
        col->overlap = overlap_new;
        col->x = x + vx * t_new;
        col->y = yw;
        col->vx = vx;
        col->vy = -vy;
        return 1;
    }
    return 0;
}
static inline void calc_brick_collision(Breakout* env, int idx,
        CollisionInfo* collision_info) {
    _Bool collision = 0;
    if (env->ball_vx > 0) {
        if (calc_vline_collision(env->brick_x[idx], env->brick_y[idx], env->brick_height,
                env->ball_x + env->ball_width, env->ball_y, env->ball_vx, env->ball_vy, env->ball_height, collision_info)) {
            collision = 1;
            collision_info->x -= env->ball_width;
        }
    }
    if (env->ball_vx < 0) {
        if (calc_vline_collision(env->brick_x[idx] + env->brick_width, env->brick_y[idx], env->brick_height,
                env->ball_x, env->ball_y, env->ball_vx, env->ball_vy, env->ball_height, collision_info)) {
            collision = 1;
        }
    }
    if (env->ball_vy > 0) {
        if (calc_hline_collision(env->brick_x[idx], env->brick_y[idx], env->brick_width,
                env->ball_x, env->ball_y + env->ball_height, env->ball_vx, env->ball_vy, env->ball_width, collision_info)) {
            collision = 1;
            collision_info->y -= env->ball_height;
        }
    }
    if (env->ball_vy < 0) {
        if (calc_hline_collision(env->brick_x[idx], env->brick_y[idx] + env->brick_height, env->brick_width,
                env->ball_x, env->ball_y, env->ball_vx, env->ball_vy, env->ball_width, collision_info)) {
            collision = 1;
        }
    }
    if (collision) {
        collision_info->brick_index = idx;
    }
}
static inline int column_index(Breakout* env, float x) {
    return (int)(x / env->brick_width);
}
static inline int row_index(Breakout* env, float y) {
    return (int)((y - 50) / env->brick_height);
}
void calc_all_brick_collisions(Breakout* env, CollisionInfo* collision_info) {
    float ball_x = env->ball_x;
    float ball_x_dst = ball_x + env->ball_vx;
    float ball_y = env->ball_y;
    float ball_y_dst = ball_y + env->ball_vy;
    float ball_width = env->ball_width;
    float ball_height = env->ball_height;
    int row_from = row_index(env, ball_y < ball_y_dst ? ball_y : ball_y_dst);
    if (row_from < 0) {
        row_from = 0;
    }
    if (row_from > env->brick_rows) {
        return;
    }
    int column_from = column_index(env, ball_x < ball_x_dst ? ball_x : ball_x_dst);
    if (column_from < 0) {
        column_from = 0;
    }
    float ball_x_end = ball_x + ball_width;
    float ball_x_dst_end = ball_x_dst + ball_width;
    int column_to = column_index(env, ball_x_dst_end > ball_x_end ? ball_x_dst_end : ball_x_end);
    if (column_to >= env->brick_cols) {
        column_to = env->brick_cols - 1;
    }
    float ball_y_end = ball_y + ball_height;
    float ball_y_dst_end = ball_y_dst + ball_height;
    int row_to = row_index(env, ball_y_dst_end > ball_y_end ? ball_y_dst_end : ball_y_end);
    if (row_to >= env->brick_rows) {
        row_to = env->brick_rows - 1;
    }
    for (int row = row_from; row <= row_to; row++) {
        for (int column = column_from; column <= column_to; column++) {
            int brick_index = row * env->brick_cols + column;
            if (env->brick_states[brick_index] == 0.0f)
                calc_brick_collision(env, brick_index, collision_info);
        }
    }
}
_Bool calc_paddle_ball_collisions(Breakout* env, CollisionInfo* collision_info) {
    float base_angle = 3.14159265358979323846264338327950288 / 4.0f;
    if (env->ball_y + env->ball_height + env->ball_vy < env->paddle_y) {
        return 0;
    }
    if (!calc_hline_collision(env->paddle_x, env->paddle_y, env->paddle_width,
          env->ball_x, env->ball_y + env->ball_height, env->ball_vx, env->ball_vy, env->ball_width,
          collision_info) || collision_info->t > 1.0f) {
        return 0;
    }
    collision_info->y -= env->ball_height;
    collision_info->brick_index = -1;
    env->hit_brick = 0;
    float relative_intersection = (
        (env->ball_x + env->ball_width / 2) - env->paddle_x) / env->paddle_width;
    float angle = -base_angle + relative_intersection * 2 * base_angle;
    env->ball_vx = sinf(angle) * env->ball_speed * 1.0f/60.0f;
    env->ball_vy = -cosf(angle) * env->ball_speed * 1.0f/60.0f;
    env->hits += 1;
    if (env->hits % 4 == 0 && env->ball_speed < env->max_ball_speed) {
        env->ball_speed += 64;
    }
    if (env->score == env->half_max_score) {
        for (int i = 0; i < env->num_bricks; i++) {
            env->brick_states[i] = 0.0;
        }
    }
    return 1;
}
void calc_all_wall_collisions(Breakout* env, CollisionInfo* collision_info) {
    if (env->ball_vx < 0) {
        if (calc_vline_collision(0, 0, env->height,
                env->ball_x, env->ball_y, env->ball_vx, env->ball_vy, env->ball_height,
                collision_info)) {
            collision_info->brick_index = -3;
        }
    }
    if (env->ball_vx > 0) {
        if (calc_vline_collision(env->width, 0, env->height,
                 env->ball_x + env->ball_width, env->ball_y, env->ball_vx, env->ball_vy, env->ball_height,
                 collision_info)) {
            collision_info->x -= env->ball_width;
            collision_info->brick_index = -3;
        }
    }
    if (env->ball_vy < 0) {
        if (calc_hline_collision(0, 0, env->width,
                 env->ball_x, env->ball_y, env->ball_vx, env->ball_vy, env->ball_width,
                 collision_info)) {
            collision_info->brick_index = -2;
        }
    }
}
void check_wall_bounds(Breakout* env) {
    float offset = env->max_ball_speed * 1.1f * 1.0f/60.0f;
    if (env->ball_x < 0) {
        env->ball_x += offset;
    }
    if (env->ball_x > env->width) {
        env->ball_x -= offset;
    }
    if (env->ball_y < 0) {
        env->ball_y += offset;
    }
}
void destroy_brick(Breakout* env, int brick_idx) {
    float gained_points = 7 - 3 * ((brick_idx / env->brick_cols) / 2);
    env->score += gained_points;
    env->brick_states[brick_idx] = 1.0;
    env->agents[0].rewards[0] += gained_points;
    if (brick_idx / env->brick_cols < 3) {
        env->ball_speed = env->max_ball_speed;
    }
}
_Bool handle_collisions(Breakout* env) {
    CollisionInfo collision_info = {
        .t = 2.0f,
        .overlap = -1.0f,
        .x = 0.0f,
        .y = 0.0f,
        .vx = 0.0f,
        .vy = 0.0f,
        .brick_index = -4,
    };
    check_wall_bounds(env);
    calc_all_brick_collisions(env, &collision_info);
    calc_all_wall_collisions(env, &collision_info);
    calc_paddle_ball_collisions(env, &collision_info);
    if (collision_info.brick_index != -1
            && collision_info.t <= 1.0f) {
        env->ball_x = collision_info.x;
        env->ball_y = collision_info.y;
        env->ball_vx = collision_info.vx;
        env->ball_vy = collision_info.vy;
        if (collision_info.brick_index >= 0) {
            destroy_brick(env, collision_info.brick_index);
        }
        if (collision_info.brick_index == -2) {
            env->paddle_width = 31;
        }
    }
    return collision_info.brick_index != -4;
}
void reset_round(Breakout* env) {
    env->balls_fired = 0;
    env->hit_brick = 0;
    env->hits = 0;
    env->ball_speed = env->initial_ball_speed;
    env->paddle_width = env->initial_paddle_width;
    env->paddle_x = env->width / 2.0 - env->paddle_width / 2;
    env->paddle_y = env->height - env->paddle_height - 10;
    env->ball_x = env->paddle_x + (env->paddle_width / 2 - env->ball_width / 2);
    env->ball_y = env->height / 2 - 30;
    env->ball_vx = 0.0;
    env->ball_vy = 0.0;
}
void puf_reset(Breakout* env) {
    env->score = 0;
    env->num_balls = 5;
    for (int i = 0; i < env->num_bricks; i++) {
        env->brick_states[i] = 0.0;
    }
    reset_round(env);
    env->tick = 0;
    compute_observations(env);
}
void step_frame(Breakout* env, float action) {
    float act = 0.0;
    if (env->balls_fired == 0) {
        env->balls_fired = 1;
        float direction = 3.14159265358979323846264338327950288 / 3.25f;
        env->ball_vy = cosf(direction) * env->ball_speed * 1.0f/60.0f;
        env->ball_vx = sinf(direction) * env->ball_speed * 1.0f/60.0f;
        if (rand_r(&env->rng) % 2 == 0) {
            env->ball_vx = -env->ball_vx;
        }
    }
     else if (action == 1) {
        act = -1.0;
    } else if (action == 2) {
        act = 1.0;
    }
    if (env->continuous){
        act = action;
    }
    env->paddle_x += act * env->paddle_speed * 1.0f/60.0f;
    if (env->paddle_x <= 0){
        env->paddle_x = fmaxf(0, env->paddle_x);
    } else {
        env->paddle_x = fminf(env->width - env->paddle_width, env->paddle_x);
    }
    if(!handle_collisions(env)){
        env->ball_x += env->ball_vx;
        env->ball_y += env->ball_vy;
    }
    if (env->ball_y >= env->paddle_y + env->paddle_height) {
        env->num_balls -= 1;
        reset_round(env);
    }
    if (env->num_balls < 0 || env->score == env->max_score) {
        env->agents[0].terminals[0] = 1;
        add_log(env);
        puf_reset(env);
    }
}
static void breakout_human_controls(Breakout *env) {
    if (!IsWindowReady() || !IsKeyDown(KEY_LEFT_SHIFT)) {
        return;
    }
    if (env->continuous) {
        float move = GetMouseWheelMove();
        env->agents[0].actions[0] = fmaxf(-1.0f, fminf(1.0f, move));
        return;
    }
    env->agents[0].actions[0] = 0.0f;
    if (IsKeyDown(KEY_LEFT) || IsKeyDown(KEY_A)) {
        env->agents[0].actions[0] = 1;
    }
    if (IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_D)) {
        env->agents[0].actions[0] = 2;
    }
}
void puf_step(Breakout* env) {
    breakout_human_controls(env);
    env->agents[0].terminals[0] = 0;
    env->agents[0].rewards[0] = 0.0;
    float action = env->agents[0].actions[0];
    for (int i = 0; i < env->frameskip; i++) {
        env->tick += 1;
        step_frame(env, action);
    }
    compute_observations(env);
}
Color BRICK_COLORS[6] = {(Color){ 230, 41, 55, 255 }, (Color){ 255, 161, 0, 255 }, (Color){ 253, 249, 0, 255 }, (Color){ 0, 228, 48, 255 }, (Color){ 102, 191, 255, 255 }, (Color){ 0, 121, 241, 255 }};
Client* make_client(Breakout* env) {
    Client* client = (Client*)calloc(1, sizeof(Client));
    client->width = env->width;
    client->height = env->height;
    client->paddle_width = env->paddle_width;
    client->paddle_height = env->paddle_height;
    client->ball_width = env->ball_width;
    client->ball_height = env->ball_height;
    InitWindow(env->width, env->height, "PufferLib Breakout");
    SetTargetFPS(60 / env->frameskip);
    client->ball = LoadTexture("resources/shared/puffers_128.png");
    return client;
}
void close_client(Client* client) {
    CloseWindow();
    free(client);
}
void puf_render(Breakout* env) {
    if (env->client == ((void *)0)) {
        env->client = make_client(env);
    }
    Client* client = env->client;
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    if (IsKeyPressed(KEY_TAB)) {
        ToggleFullscreen();
    }
    breakout_human_controls(env);
    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});
    DrawRectangle(env->paddle_x, env->paddle_y,
        env->paddle_width, env->paddle_height, (Color){0, 255, 255, 255});
    DrawTexturePro(
        client->ball,
        (Rectangle){
            (env->ball_vx > 0) ? 0 : 128,
            0, 128, 128,
        },
        (Rectangle){
            env->ball_x,
            env->ball_y,
            env->ball_width,
            env->ball_height
        },
        (Vector2){0, 0},
        0,
        (Color){ 255, 255, 255, 255 }
    );
    for (int row = 0; row < env->brick_rows; row++) {
        for (int col = 0; col < env->brick_cols; col++) {
            int brick_idx = row * env->brick_cols + col;
            if (env->brick_states[brick_idx] == 1) {
                continue;
            }
            int x = env->brick_x[brick_idx];
            int y = env->brick_y[brick_idx];
            Color brick_color = BRICK_COLORS[row];
            DrawRectangle(x, y, env->brick_width, env->brick_height, brick_color);
        }
    }
    DrawText(TextFormat("Score: %i", env->score), 10, 10, 20, (Color){ 255, 255, 255, 255 });
    DrawText(TextFormat("Balls: %i", env->num_balls), client->width - 80, 10, 20, (Color){ 255, 255, 255, 255 });
    EndDrawing();
    puf_web_vsync();
}

