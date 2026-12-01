//go:build windows && amd64

// Command goproducer writes synthetic trades into a shmfeed ring that Python created (Windows only).
//
//	python: ring = shmfeed.ring.Ring.create("tgshm_go", capacity=1024)
//	go run . -name tgshm_go -n 1000
//
// Same layout as shmfeed/ring.py, and x86-64 only like the Python side. On amd64, stores become
// visible in program order, so the plain payload stores cannot pass `Seq = 2n+1`. On arm64,
// atomic.StoreInt64 is only a release store: later plain stores may become visible before it,
// and a reader could accept a half-new record. arm64 would need the payload written with atomic
// stores too (math.Float64bits for the floats), and readers that use atomic loads.
package main

import (
	"flag"
	"fmt"
	"os"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"
)

const (
	magic   = 0x474E524D48534754 // "TGSHMRNG" little-endian
	version = 1
)

type header struct {
	Magic      uint64
	Version    uint32
	RecordSize uint32
	Capacity   uint64
	WriteSeq   int64
	_          [32]byte
}

type record struct {
	Seq      int64
	Price    float64
	Qty      float64
	ExchTs   int64 // ms
	RecvTs   int64 // ns
	SymbolID uint32
	Flags    uint32
	_        [16]byte
}

// The syscall package has CreateFileMapping but not OpenFileMapping, which is what opening an existing name needs.
var openFileMapping = syscall.NewLazyDLL("kernel32.dll").NewProc("OpenFileMappingW")

func fail(format string, a ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", a...)
	os.Exit(1)
}

func main() {
	name := flag.String("name", "", "ring name, as created by Python")
	n := flag.Int("n", 1000, "records to write")
	flag.Parse()

	p, err := syscall.UTF16PtrFromString(*name)
	if err != nil || *name == "" {
		fail("bad -name %q", *name)
	}
	r, _, err := openFileMapping.Call(syscall.FILE_MAP_WRITE, 0, uintptr(unsafe.Pointer(p)))
	if r == 0 {
		fail("open mapping %s: %v", *name, err)
	}
	h := syscall.Handle(r)
	defer syscall.CloseHandle(h)
	addr, err := syscall.MapViewOfFile(h, syscall.FILE_MAP_WRITE, 0, 0, 0)
	if err != nil {
		fail("map view: %v", err)
	}
	defer syscall.UnmapViewOfFile(addr)

	// Reinterpret the address bits once (vet flags a plain uintptr conversion). Safe: the view is OS memory
	// that the Go GC never moves or frees, and it stays mapped until the deferred UnmapViewOfFile.
	base := *(*unsafe.Pointer)(unsafe.Pointer(&addr))
	hdr := (*header)(base)
	if hdr.Magic != magic || hdr.Version != version || hdr.RecordSize != uint32(unsafe.Sizeof(record{})) {
		fail("%s: not a v%d trade ring", *name, version)
	}
	slots := unsafe.Slice((*record)(unsafe.Add(base, unsafe.Sizeof(header{}))), hdr.Capacity)
	mask := int64(hdr.Capacity - 1)

	next := atomic.LoadInt64(&hdr.WriteSeq) // single producer: resume after the last published record
	for i := 0; i < *n; i++ {
		s := &slots[next&mask]
		atomic.StoreInt64(&s.Seq, 2*next+1) // busy; the plain stores below stay behind it on amd64 only (see top)
		s.Price, s.Qty, s.ExchTs, s.RecvTs = 100+float64(i), 0.5, int64(i), time.Now().UnixNano()
		s.SymbolID, s.Flags = uint32(i%3), uint32(i&1)
		atomic.StoreInt64(&s.Seq, 2*next+2) // holds record `next`
		next++
		atomic.StoreInt64(&hdr.WriteSeq, next) // publish
	}
	fmt.Printf("wrote %d records, write_seq=%d\n", *n, next)
}
