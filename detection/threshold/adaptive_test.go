package threshold

import (
	"context"
	"math"
	"sync"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
)

func newCalc(t *testing.T) *Calculator {
	t.Helper()
	mr := miniredis.RunT(t)
	return New(redis.NewClient(&redis.Options{Addr: mr.Addr()}))
}

func history(amounts ...float64) CardThreshold {
	var ct CardThreshold
	for _, a := range amounts {
		ct.Observe(a)
	}
	return ct
}

func repeat(v float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

func TestAdjustRules(t *testing.T) {
	cases := []struct {
		name   string
		ct     CardThreshold
		amount float64
		want   float32
	}{
		{"too little history uses the global threshold", history(repeat(50, 9)...), 5000, 0.5},
		{"steady small spender, normal amount", history(repeat(50, 10)...), 50, 0.4},
		{"steady small spender, 4x spike", history(repeat(50, 10)...), 200, 0.32},
		{"steady small spender, 6x spike hits the floor", history(repeat(50, 10)...), 300, 0.3},
		{"big spender, normal amount", history(repeat(800, 10)...), 800, 0.6},
		{"mid spender with varied amounts", history(100, 400, 250, 300, 150, 350, 200, 300, 250, 260), 250, 0.55},
	}
	for _, c := range cases {
		got := Adjust(c.ct, c.amount, 0.5)
		if math.Abs(float64(got-c.want)) > 1e-6 {
			t.Errorf("%s: got %.3f, want %.3f", c.name, got, c.want)
		}
	}
}

func TestObserveMatchesTwoPassStatistics(t *testing.T) {
	xs := []float64{12, 250, 31.5, 99, 1500, 7, 64, 64, 300.25}
	ct := history(xs...)
	var mean float64
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	var ss float64
	for _, x := range xs {
		ss += (x - mean) * (x - mean)
	}
	sd := math.Sqrt(ss / float64(len(xs)-1))
	if math.Abs(ct.AvgSpend-mean) > 1e-9 || math.Abs(ct.SpendStdDev-sd) > 1e-9 {
		t.Fatalf("Welford mean %v sd %v, two-pass mean %v sd %v", ct.AvgSpend, ct.SpendStdDev, mean, sd)
	}
}

// The callers used to update the stats first and then ask for the
// threshold, so a spike was compared with an average that already held it.
func TestThresholdIsJudgedOnHistoryBeforeTheTransaction(t *testing.T) {
	c := newCalc(t)
	ctx := context.Background()
	for i := 0; i < 10; i++ {
		if err := c.UpdateStats(ctx, "c1", 50); err != nil {
			t.Fatal(err)
		}
	}
	before := c.GetThreshold(ctx, "c1", 300) // 6x the card's normal
	if before != 0.3 {
		t.Fatalf("threshold before update %.3f, want 0.30", before)
	}
	if err := c.UpdateStats(ctx, "c1", 300); err != nil {
		t.Fatal(err)
	}
	// Asking afterwards (the old order) gives a laxer threshold: the spike
	// pulled the average up to ~73, so it looks like only ~4x.
	if after := c.GetThreshold(ctx, "c1", 300); after <= before {
		t.Fatalf("expected the old order to be laxer: before %.3f after %.3f", before, after)
	}
}

func TestConcurrentUpdatesAreNotLost(t *testing.T) {
	c := newCalc(t)
	ctx := context.Background()
	const n = 64
	var wg sync.WaitGroup
	errs := make(chan error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- c.UpdateStats(ctx, "busy", 10)
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	ct, err := c.load(ctx, "busy")
	if err != nil {
		t.Fatal(err)
	}
	if ct.TxnCount != n {
		t.Fatalf("stored %d transactions, want %d: concurrent updates were lost", ct.TxnCount, n)
	}
}

func TestRedisDownFallsBackToGlobal(t *testing.T) {
	mr := miniredis.RunT(t)
	c := New(redis.NewClient(&redis.Options{Addr: mr.Addr()}))
	mr.Close()
	if got := c.GetThreshold(context.Background(), "c1", 100); got != 0.5 {
		t.Fatalf("got %.3f with Redis down, want the global 0.5", got)
	}
}
