/*
 * ============================================================
 *   ARTIFICIAL STOCK EXCHANGE SIMULATOR
 *   Core Logic in C — Educational Project
 * ============================================================
 *
 * FEATURES:
 *   - Stock market data structures (struct Stock, struct Portfolio)
 *   - Price simulation using Gaussian noise + trend (Box-Muller transform)
 *   - Buy / Sell order execution with validation
 *   - Portfolio tracking with P&L calculation
 *   - Market index computation (weighted average)
 *   - Transaction history with circular buffer
 *   - News event system with market impact
 *   - Volatility tracking (rolling standard deviation)
 *
 * This file represents the C logic that drives the simulator.
 * The same algorithms are ported to JavaScript for the web UI.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ─── Constants ────────────────────────────────────────────── */
#define MAX_STOCKS        10
#define MAX_TICKER_LEN    8
#define MAX_NAME_LEN      48
#define PRICE_HISTORY_LEN 60      /* ticks stored per stock     */
#define TXN_HISTORY_LEN   100     /* circular transaction buffer */
#define INITIAL_CASH      50000.0 /* starting portfolio cash ($) */
#define COMMISSION_RATE   0.001   /* 0.1% per trade              */
#define TICK_INTERVAL_MS  1500    /* milliseconds between ticks  */

/* ─── Enumerations ──────────────────────────────────────────── */
typedef enum { ORDER_BUY, ORDER_SELL } OrderType;
typedef enum { NEWS_POSITIVE, NEWS_NEGATIVE, NEWS_NEUTRAL } NewsType;

/* ─── Stock Structure ───────────────────────────────────────── */
typedef struct {
    char   ticker[MAX_TICKER_LEN];  /* e.g. "APPL"               */
    char   name[MAX_NAME_LEN];      /* e.g. "Apple Inc."          */
    double price;                   /* current price ($)          */
    double open_price;              /* price at session open      */
    double prev_close;              /* previous session close     */
    double high;                    /* session high               */
    double low;                     /* session low                */
    double drift;                   /* µ: long-term trend (daily) */
    double volatility;              /* σ: annualised volatility   */
    long   volume;                  /* shares traded this session */
    double price_history[PRICE_HISTORY_LEN]; /* circular price log */
    int    history_head;            /* write pointer into history */
    int    history_count;           /* how many entries are valid */
    double sector_beta;             /* sensitivity to market move */
} Stock;

/* ─── Transaction Record ────────────────────────────────────── */
typedef struct {
    char   ticker[MAX_TICKER_LEN];
    OrderType type;
    int    qty;
    double price;
    double commission;
    double timestamp;               /* seconds since epoch        */
    int    valid;                   /* 1 = slot occupied          */
} Transaction;

/* ─── Portfolio Holding ─────────────────────────────────────── */
typedef struct {
    char   ticker[MAX_TICKER_LEN];
    int    qty;
    double avg_cost;                /* volume-weighted avg cost   */
} Holding;

/* ─── Portfolio ─────────────────────────────────────────────── */
typedef struct {
    double   cash;
    Holding  holdings[MAX_STOCKS];
    int      holding_count;
    Transaction txn_buf[TXN_HISTORY_LEN]; /* circular buffer      */
    int      txn_head;
    int      txn_count;
    double   peak_value;            /* for max drawdown calc      */
} Portfolio;

/* ─── News Event ────────────────────────────────────────────── */
typedef struct {
    char      headline[128];
    NewsType  type;
    char      ticker[MAX_TICKER_LEN]; /* "" = market-wide        */
    double    impact;               /* price shock factor (±0..1) */
    int       duration;             /* ticks the effect persists  */
    int       remaining;
} NewsEvent;

/* ─── Market State ──────────────────────────────────────────── */
typedef struct {
    Stock      stocks[MAX_STOCKS];
    int        stock_count;
    Portfolio  portfolio;
    NewsEvent  active_news[5];
    int        news_count;
    long       tick;                /* simulation tick counter    */
    double     market_index;        /* weighted-average price idx */
    double     market_index_base;   /* base for % change calc     */
} Market;

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 1 — Box-Muller Transform (Gaussian Random Number)
 *  Converts two uniform random numbers into a standard normal
 *  variate: Z ~ N(0,1).  Used for Geometric Brownian Motion.
 * ══════════════════════════════════════════════════════════════ */
double box_muller_normal(void) {
    double u1, u2;
    do { u1 = (double)rand() / RAND_MAX; } while (u1 == 0.0);
    u2 = (double)rand() / RAND_MAX;
    /* Z = sqrt(-2 ln u1) * cos(2π u2) */
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 2 — Geometric Brownian Motion (GBM) Price Tick
 *  Models stock price as: S(t+dt) = S(t) * exp((µ - σ²/2)*dt + σ*√dt*Z)
 *  Where µ=drift, σ=volatility, Z~N(0,1), dt=time step.
 * ══════════════════════════════════════════════════════════════ */
double gbm_next_price(double S, double mu, double sigma, double dt) {
    double Z  = box_muller_normal();
    double exp_term = (mu - 0.5 * sigma * sigma) * dt + sigma * sqrt(dt) * Z;
    return S * exp(exp_term);
}

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 3 — Market Tick (advance all stocks by one step)
 * ══════════════════════════════════════════════════════════════ */
void market_tick(Market *m) {
    double dt = 1.0 / 252.0;  /* one trading day fraction       */
    m->tick++;

    /* apply active news shocks */
    double news_impacts[MAX_STOCKS] = {0};
    for (int i = 0; i < m->news_count; i++) {
        NewsEvent *ne = &m->active_news[i];
        if (ne->remaining <= 0) continue;
        ne->remaining--;
        for (int j = 0; j < m->stock_count; j++) {
            if (ne->ticker[0] == '\0' ||
                strcmp(ne->ticker, m->stocks[j].ticker) == 0) {
                news_impacts[j] += ne->impact * ne->remaining / ne->duration;
            }
        }
    }

    double total_weight = 0.0, weighted_price = 0.0;

    for (int i = 0; i < m->stock_count; i++) {
        Stock *s = &m->stocks[i];

        /* GBM step */
        double new_price = gbm_next_price(s->price, s->drift, s->volatility, dt);

        /* add news impact (proportional shock) */
        new_price *= (1.0 + news_impacts[i]);

        /* clamp price > 0.01 */
        if (new_price < 0.01) new_price = 0.01;

        s->price = new_price;

        /* update session high/low */
        if (new_price > s->high) s->high = new_price;
        if (new_price < s->low)  s->low  = new_price;

        /* simulate volume: base + random + price-move corr */
        double move = fabs(new_price - s->prev_close) / s->prev_close;
        s->volume += (long)(1000 + 5000 * move + rand() % 2000);

        /* push to circular price history */
        s->price_history[s->history_head] = new_price;
        s->history_head = (s->history_head + 1) % PRICE_HISTORY_LEN;
        if (s->history_count < PRICE_HISTORY_LEN) s->history_count++;

        /* market index contribution (equal weight for simplicity) */
        total_weight   += 1.0;
        weighted_price += new_price;
    }

    m->market_index = weighted_price / total_weight;
}

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 4 — Execute Order (Buy / Sell)
 *  Validates funds/shares, applies commission, updates portfolio.
 * ══════════════════════════════════════════════════════════════ */
typedef enum { OK, ERR_INSUFFICIENT_FUNDS, ERR_INSUFFICIENT_SHARES,
               ERR_INVALID_QTY, ERR_STOCK_NOT_FOUND } OrderResult;

OrderResult execute_order(Market *m, const char *ticker,
                          OrderType type, int qty) {
    if (qty <= 0) return ERR_INVALID_QTY;

    /* find stock */
    Stock *s = NULL;
    for (int i = 0; i < m->stock_count; i++) {
        if (strcmp(m->stocks[i].ticker, ticker) == 0) {
            s = &m->stocks[i]; break;
        }
    }
    if (!s) return ERR_STOCK_NOT_FOUND;

    Portfolio *p = &m->portfolio;
    double total_cost  = s->price * qty;
    double commission  = total_cost * COMMISSION_RATE;

    if (type == ORDER_BUY) {
        if (p->cash < total_cost + commission)
            return ERR_INSUFFICIENT_FUNDS;

        p->cash -= (total_cost + commission);

        /* find or create holding */
        Holding *h = NULL;
        for (int i = 0; i < p->holding_count; i++) {
            if (strcmp(p->holdings[i].ticker, ticker) == 0) {
                h = &p->holdings[i]; break;
            }
        }
        if (!h) {
            h = &p->holdings[p->holding_count++];
            strncpy(h->ticker, ticker, MAX_TICKER_LEN - 1);
            h->qty = 0; h->avg_cost = 0.0;
        }
        /* VWAP update: new_avg = (old_qty*old_avg + new_qty*price) / total */
        h->avg_cost = (h->qty * h->avg_cost + qty * s->price)
                      / (h->qty + qty);
        h->qty += qty;

    } else { /* SELL */
        Holding *h = NULL;
        for (int i = 0; i < p->holding_count; i++) {
            if (strcmp(p->holdings[i].ticker, ticker) == 0) {
                h = &p->holdings[i]; break;
            }
        }
        if (!h || h->qty < qty) return ERR_INSUFFICIENT_SHARES;

        p->cash += (total_cost - commission);
        h->qty  -= qty;
    }

    /* record transaction in circular buffer */
    Transaction *tx = &p->txn_buf[p->txn_head];
    strncpy(tx->ticker, ticker, MAX_TICKER_LEN - 1);
    tx->type       = type;
    tx->qty        = qty;
    tx->price      = s->price;
    tx->commission = commission;
    tx->timestamp  = (double)time(NULL);
    tx->valid      = 1;
    p->txn_head    = (p->txn_head + 1) % TXN_HISTORY_LEN;
    if (p->txn_count < TXN_HISTORY_LEN) p->txn_count++;

    /* add market impact: large trades move price slightly */
    double impact = 0.0001 * (qty / 100.0);
    if (type == ORDER_BUY)  s->price *= (1.0 + impact);
    else                    s->price *= (1.0 - impact);

    return OK;
}

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 5 — Portfolio Value & P&L Calculation
 * ══════════════════════════════════════════════════════════════ */
double portfolio_total_value(const Market *m) {
    double value = m->portfolio.cash;
    for (int i = 0; i < m->portfolio.holding_count; i++) {
        const Holding *h = &m->portfolio.holdings[i];
        if (h->qty == 0) continue;
        for (int j = 0; j < m->stock_count; j++) {
            if (strcmp(m->stocks[j].ticker, h->ticker) == 0) {
                value += h->qty * m->stocks[j].price;
                break;
            }
        }
    }
    return value;
}

double portfolio_unrealized_pnl(const Market *m) {
    double pnl = 0.0;
    for (int i = 0; i < m->portfolio.holding_count; i++) {
        const Holding *h = &m->portfolio.holdings[i];
        if (h->qty == 0) continue;
        for (int j = 0; j < m->stock_count; j++) {
            if (strcmp(m->stocks[j].ticker, h->ticker) == 0) {
                pnl += h->qty * (m->stocks[j].price - h->avg_cost);
                break;
            }
        }
    }
    return pnl;
}

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 6 — Rolling Volatility (std dev of log-returns)
 *  Uses the last N price history entries.
 * ══════════════════════════════════════════════════════════════ */
double rolling_volatility(const Stock *s, int window) {
    if (s->history_count < 2) return 0.0;
    int n = (window < s->history_count) ? window : s->history_count;

    double log_returns[PRICE_HISTORY_LEN];
    int    lr_count = 0;

    /* walk backwards through circular buffer */
    for (int i = 1; i < n; i++) {
        int cur  = (s->history_head - 1 - i + PRICE_HISTORY_LEN) % PRICE_HISTORY_LEN;
        int prev = (s->history_head - 2 - i + PRICE_HISTORY_LEN) % PRICE_HISTORY_LEN;
        if (s->price_history[prev] > 0)
            log_returns[lr_count++] = log(s->price_history[cur]
                                          / s->price_history[prev]);
    }
    if (lr_count < 2) return 0.0;

    /* mean */
    double mean = 0.0;
    for (int i = 0; i < lr_count; i++) mean += log_returns[i];
    mean /= lr_count;

    /* variance */
    double var = 0.0;
    for (int i = 0; i < lr_count; i++) {
        double d = log_returns[i] - mean;
        var += d * d;
    }
    var /= (lr_count - 1);
    return sqrt(var);  /* annualise by caller if desired */
}

/* ══════════════════════════════════════════════════════════════
 *  ALGORITHM 7 — Market Initialisation
 * ══════════════════════════════════════════════════════════════ */
void market_init(Market *m) {
    memset(m, 0, sizeof(Market));
    srand((unsigned)time(NULL));

    /* define 8 stocks with realistic parameters */
    const char *tickers[] = {"APEX","BLCK","CTRL","DRIV","ENRG","FNTK","GRWT","HYDX"};
    const char *names[]   = {"Apex Systems","Blackstone Tech","ControlSoft","Drivera Inc",
                              "EnerCore","FinTech Labs","GrowthBase","HydroX"};
    double  prices[]     = {142.50,  87.30, 231.00,  56.80, 198.40,  45.20, 320.00, 112.60};
    double  drifts[]     = { 0.08,   0.05,  0.12,  -0.02,   0.07,   0.15,   0.10,   0.03};
    double  vols[]       = { 0.22,   0.30,  0.18,   0.35,   0.25,   0.40,   0.20,   0.28};

    m->stock_count = 8;
    for (int i = 0; i < m->stock_count; i++) {
        Stock *s = &m->stocks[i];
        strncpy(s->ticker, tickers[i], MAX_TICKER_LEN - 1);
        strncpy(s->name,   names[i],   MAX_NAME_LEN  - 1);
        s->price       = prices[i];
        s->open_price  = prices[i];
        s->prev_close  = prices[i];
        s->high        = prices[i];
        s->low         = prices[i];
        s->drift       = drifts[i];
        s->volatility  = vols[i];
        s->sector_beta = 0.8 + (rand() % 40) / 100.0;
    }

    m->portfolio.cash        = INITIAL_CASH;
    m->portfolio.holding_count = 0;
    m->portfolio.txn_head    = 0;
    m->portfolio.txn_count   = 0;
    m->portfolio.peak_value  = INITIAL_CASH;

    /* compute initial index */
    double sum = 0.0;
    for (int i = 0; i < m->stock_count; i++) sum += m->stocks[i].price;
    m->market_index      = sum / m->stock_count;
    m->market_index_base = m->market_index;
}

/* ─── Demo / test run (compile & run to verify logic) ───────── */
int main(void) {
    Market m;
    market_init(&m);

    printf("=== Stock Exchange Simulator — Logic Test ===\n\n");
    printf("Initial cash: $%.2f\n", m.portfolio.cash);
    printf("Market index: %.2f\n\n", m.market_index);

    /* run 5 ticks */
    for (int t = 0; t < 5; t++) {
        market_tick(&m);
        printf("Tick %d: ", t + 1);
        for (int i = 0; i < m.stock_count; i++)
            printf("%s=%.2f ", m.stocks[i].ticker, m.stocks[i].price);
        printf("\n");
    }

    /* buy 10 shares of APEX */
    OrderResult r = execute_order(&m, "APEX", ORDER_BUY, 10);
    printf("\nBuy 10 APEX: %s\n", r == OK ? "OK" : "FAILED");
    printf("Cash after buy: $%.2f\n", m.portfolio.cash);

    /* run 5 more ticks */
    for (int t = 0; t < 5; t++) market_tick(&m);

    /* sell 5 APEX */
    r = execute_order(&m, "APEX", ORDER_SELL, 5);
    printf("Sell 5 APEX: %s\n", r == OK ? "OK" : "FAILED");

    double total  = portfolio_total_value(&m);
    double pnl    = portfolio_unrealized_pnl(&m);
    double vol    = rolling_volatility(&m.stocks[0], 10);

    printf("\nPortfolio value:     $%.2f\n", total);
    printf("Unrealized P&L:      $%.2f\n", pnl);
    printf("APEX rolling vol:    %.4f\n", vol);

    return 0;
}
