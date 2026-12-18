package graph

import (
	"context"
	"fmt"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
)

func newDetector(t *testing.T) *Detector {
	t.Helper()
	mr := miniredis.RunT(t)
	return New(redis.NewClient(&redis.Options{Addr: mr.Addr()}))
}

func TestRingScoreTiers(t *testing.T) {
	cases := []struct {
		cards int
		want  float32
	}{{1, 0}, {2, 0}, {3, 0.3}, {5, 0.6}, {7, 0.8}, {10, 1.0}, {25, 1.0}}
	for _, c := range cases {
		d := newDetector(t)
		ctx := context.Background()
		for i := 0; i < c.cards; i++ {
			if err := d.RecordTransaction(ctx, fmt.Sprintf("card%d", i), "m1", 20); err != nil {
				t.Fatal(err)
			}
		}
		s, err := d.DetectRing(ctx, "card0", "m1")
		if err != nil {
			t.Fatal(err)
		}
		if s.CardCount != c.cards || s.RiskScore != c.want {
			t.Errorf("%d cards: got count %d score %.1f, want score %.1f", c.cards, s.CardCount, s.RiskScore, c.want)
		}
	}
}

func TestOneCardManyTimesIsNotARing(t *testing.T) {
	d := newDetector(t)
	ctx := context.Background()
	for i := 0; i < 12; i++ { // one card, twelve purchases, different amounts
		if err := d.RecordTransaction(ctx, "card-a", "m1", float64(10+i)); err != nil {
			t.Fatal(err)
		}
	}
	s, err := d.DetectRing(ctx, "card-a", "m1")
	if err != nil {
		t.Fatal(err)
	}
	if s.CardCount != 1 || s.RiskScore != 0 {
		t.Fatalf("got %d cards, score %.1f; repeat purchases by one card must not look like a ring", s.CardCount, s.RiskScore)
	}
}

func TestCardConnectionsCountRiskyMerchants(t *testing.T) {
	d := newDetector(t)
	ctx := context.Background()
	// card-x uses three merchants; only m-ring is shared with 5+ other cards.
	for _, m := range []string{"m-ring", "m-quiet", "m-other"} {
		if err := d.TrackCardMerchant(ctx, "card-x", m); err != nil {
			t.Fatal(err)
		}
		if err := d.RecordTransaction(ctx, "card-x", m, 5); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < 5; i++ {
		if err := d.RecordTransaction(ctx, fmt.Sprintf("mule%d", i), "m-ring", 5); err != nil {
			t.Fatal(err)
		}
	}
	n, err := d.GetCardConnections(ctx, "card-x")
	if err != nil {
		t.Fatal(err)
	}
	if n != 1 {
		t.Fatalf("got %d risky connections, want 1", n)
	}
}
