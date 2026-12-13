//go:build windows

package main

import (
	"io"
	"net"
	"testing"
	"unsafe"
)

// The struct must match TCP_INFO_v0's C layout, and SIO_TCP_INFO must work without admin rights.
func TestTCPInfo(t *testing.T) {
	if n := unsafe.Sizeof(tcpInfoV0{}); n != 88 {
		t.Fatalf("tcpInfoV0 is %d bytes, TCP_INFO_v0 is 88", n)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		c, err := ln.Accept()
		if err == nil {
			c.Write(make([]byte, 12345))
			c.Close()
		}
	}()
	c, err := net.Dial("tcp", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := io.ReadFull(c, make([]byte, 12345)); err != nil {
		t.Fatal(err)
	}
	i, ok := readTCPInfo(c)
	if !ok {
		t.Fatal("SIO_TCP_INFO failed")
	}
	if i.BytesIn != 12345 || i.Mss == 0 {
		t.Fatalf("BytesIn %d (want 12345), Mss %d", i.BytesIn, i.Mss)
	}
}
