//go:build windows

package main

import (
	"net"
	"syscall"
	"unsafe"
)

// SIO_TCP_INFO (Windows 10 1703+) reads a connection's TCP_INFO without admin rights, unlike the ESTATS API.
const sioTCPInfo = 0xD8000027 // _WSAIORW(IOC_VENDOR, 39)

// tcpInfoV0 is TCP_INFO_v0 from mstcpip.h; Go's natural alignment gives the C layout (88 bytes).
type tcpInfoV0 struct {
	State             uint32
	Mss               uint32
	ConnectionTimeMs  uint64
	TimestampsEnabled uint8
	RttUs             uint32
	MinRttUs          uint32
	BytesInFlight     uint32
	Cwnd              uint32
	SndWnd            uint32
	RcvWnd            uint32
	RcvBuf            uint32
	BytesOut          uint64
	BytesIn           uint64
	BytesReordered    uint32
	BytesRetrans      uint32
	FastRetrans       uint32
	DupAcksIn         uint32
	TimeoutEpisodes   uint32
	SynRetrans        uint8
}

func readTCPInfo(c net.Conn) (tcpInfoV0, bool) {
	var info tcpInfoV0
	sc, ok := c.(syscall.Conn)
	if !ok {
		return info, false
	}
	raw, err := sc.SyscallConn()
	if err != nil {
		return info, false
	}
	var ver, ret uint32
	var ioErr error
	if err := raw.Control(func(fd uintptr) {
		ioErr = syscall.WSAIoctl(syscall.Handle(fd), sioTCPInfo, (*byte)(unsafe.Pointer(&ver)), 4,
			(*byte)(unsafe.Pointer(&info)), uint32(unsafe.Sizeof(info)), &ret, nil, 0)
	}); err != nil || ioErr != nil {
		return info, false
	}
	return info, true
}

func tcpInfo(c net.Conn) (tcpStats, bool) {
	i, ok := readTCPInfo(c)
	if !ok {
		return tcpStats{}, false
	}
	return tcpStats{
		rttMs: float64(i.RttUs) / 1000, minRttMs: float64(i.MinRttUs) / 1000, rcvWnd: uint64(i.RcvWnd),
		bytesReordered: uint64(i.BytesReordered), bytesRetrans: uint64(i.BytesRetrans),
		timeoutEpisodes: uint64(i.TimeoutEpisodes), dupAcksIn: uint64(i.DupAcksIn),
	}, true
}
