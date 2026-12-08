// Package clock reads QueryPerformanceCounter. Go's time.Now on Windows moves in ~0.5 ms steps, too coarse for
// microsecond latencies; Rust's Instant and C++'s steady_clock read this same counter, so all three measure alike.
package clock

import (
	"syscall"
	"unsafe"
)

var (
	k32  = syscall.NewLazyDLL("kernel32.dll")
	qpc  = k32.NewProc("QueryPerformanceCounter").Addr()
	freq int64
)

func init() {
	syscall.SyscallN(k32.NewProc("QueryPerformanceFrequency").Addr(), uintptr(unsafe.Pointer(&freq)))
}

// Now is a monotonic time in nanoseconds.
func Now() int64 {
	var c int64
	syscall.SyscallN(qpc, uintptr(unsafe.Pointer(&c)))
	return c/freq*1e9 + c%freq*1e9/freq
}
