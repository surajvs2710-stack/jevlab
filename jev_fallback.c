/* jev_fallback.c — deterministic decision fallback engine, compiled C.
 *
 * This is NOT a neural model. It is a transparent, zero-dependency heuristic
 * used ONLY when every real decision-model backend (Verdict, Laya, …) is
 * unreachable. Every answer is labelled backend="c-fallback" so it can never
 * be mistaken for a model judgement.
 *
 * Protocol (stdin -> stdout, one JSON object each):
 *   in:  {"task": "<text>", "options": ["A","B","C"], "mode": "choice"|"score"}
 *   out: {"backend":"c-fallback","choice":"<key>","confidence":0.5,
 *         "signals":{"urgency":0|1,"risk":0|1,"tie":0|1},
 *         "reason":"<human-readable, deterministic>",
 *         "note":"deterministic heuristic engine; not a neural model"}
 *
 * Decision logic (fully deterministic, no randomness):
 *   - keyword signals: urgency / risk word lists (lowercased substring match)
 *   - choice: if exactly one option's label text contains a decisive keyword
 *     ("yes"/"approve"/"best") pick it; else FNV-1a hash of the task picks an
 *     option index — deterministic per task text, uniform-ish, honest about it.
 *   - score: map signal count to 1..5 (more signals -> higher score).
 *   - confidence is FIXED at 0.5: a heuristic must never claim high confidence.
 *
 * Build: gcc -O2 -std=c11 -Wall -o jev_fallback jev_fallback.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>

#define MAX_IN 65536
#define MAX_OPTS 32
#define MAX_OPTLEN 256

static uint64_t fnv1a(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; }
    return h;
}

/* lowercase copy of src into dst (dst must hold strlen(src)+1) */
static void lower_copy(char *dst, const char *src) {
    while (*src) *dst++ = (char)tolower((unsigned char)*src++);
    *dst = '\0';
}

static int contains_any(const char *hay, const char *const *words, int n) {
    for (int i = 0; i < n; i++)
        if (strstr(hay, words[i])) return 1;
    return 0;
}

static const char *const URGENCY_WORDS[] = {
    "urgent", "asap", "immediately", "critical", "emergency", "deadline",
    "blocker", "outage", "sev1", "sev-1", "p0"
};
static const char *const RISK_WORDS[] = {
    "risk", "danger", "loss", "fraud", "breach", "lawsuit", "penalty",
    "irreversible", "delete", "wipe"
};
static const char *const DECISIVE_WORDS[] = {
    "approve", "yes", "best", "recommended", "correct"
};

/* Minimal JSON string extraction: find "key" then the next "..." value.
 * Returns 1 on success, value copied into out (unescaped for \" and \\). */
static int json_get_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p) return 0;
    p = strchr(p + 1, '"');
    if (!p) return 0;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) {
        if (*p == '\\' && (p[1] == '"' || p[1] == '\\')) p++;
        out[i++] = *p++;
    }
    out[i] = '\0';
    return 1;
}

/* Extract up to MAX_OPTS option strings from "options":[...]. */
static int json_get_options(const char *json, char opts[][MAX_OPTLEN]) {
    const char *p = strstr(json, "\"options\"");
    if (!p) return 0;
    p = strchr(p, '[');
    if (!p) return 0;
    p++;
    int n = 0;
    while (*p && *p != ']' && n < MAX_OPTS) {
        while (*p && *p != '"' && *p != ']') p++;
        if (*p != '"') break;
        p++;
        size_t i = 0;
        while (*p && *p != '"' && i + 1 < MAX_OPTLEN) {
            if (*p == '\\' && (p[1] == '"' || p[1] == '\\')) p++;
            opts[n][i++] = *p++;
        }
        opts[n][i] = '\0';
        n++;
        if (*p == '"') p++;
    }
    return n;
}

static void json_escape(FILE *f, const char *s) {
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
}

int main(void) {
    static char input[MAX_IN];
    size_t len = fread(input, 1, sizeof input - 1, stdin);
    input[len] = '\0';

    char task[8192] = {0}, mode[32] = {0};
    json_get_str(input, "task", task, sizeof task);
    if (!json_get_str(input, "mode", mode, sizeof mode))
        strcpy(mode, "choice");

    char opts[MAX_OPTS][MAX_OPTLEN];
    int nopts = json_get_options(input, opts);

    static char low[8192];
    lower_copy(low, task);
    int urgency = contains_any(low, URGENCY_WORDS,
                               (int)(sizeof URGENCY_WORDS / sizeof URGENCY_WORDS[0]));
    int risk = contains_any(low, RISK_WORDS,
                            (int)(sizeof RISK_WORDS / sizeof RISK_WORDS[0]));

    char choice[MAX_OPTLEN] = {0};
    char reason[512];
    int tie = 0;

    if (strcmp(mode, "score") == 0) {
        int score = 3 + urgency + risk;          /* 3..5 */
        if (score > 5) score = 5;
        snprintf(choice, sizeof choice, "%d", score);
        snprintf(reason, sizeof reason,
                 "heuristic score=%d from signals {urgency=%d, risk=%d}; "
                 "fixed low-information mapping, not a model judgement",
                 score, urgency, risk);
    } else { /* choice */
        if (nopts == 0) {
            strcpy(choice, "none");
            strcpy(reason, "no options provided; nothing to choose");
        } else {
            /* decisive keyword inside an option label wins */
            int win = -1, wins = 0;
            for (int i = 0; i < nopts; i++) {
                static char olow[MAX_OPTLEN];
                lower_copy(olow, opts[i]);
                if (contains_any(olow, DECISIVE_WORDS,
                                 (int)(sizeof DECISIVE_WORDS / sizeof DECISIVE_WORDS[0]))) {
                    win = i; wins++;
                }
            }
            if (wins == 1) {
                strncpy(choice, opts[win], sizeof choice - 1);
                snprintf(reason, sizeof reason,
                         "option '%s' contains a decisive keyword; deterministic rule",
                         opts[win]);
            } else {
                uint64_t h = fnv1a(task);
                int idx = (int)(h % (uint64_t)nopts);
                strncpy(choice, opts[idx], sizeof choice - 1);
                tie = (wins > 1);
                snprintf(reason, sizeof reason,
                         "no decisive signal; FNV-1a(task) mod %d = %d — "
                         "deterministic tie-break, uniform-ish, honest about it",
                         nopts, idx);
            }
        }
        if (urgency || risk) {
            char extra[128];
            snprintf(extra, sizeof extra, " signals {urgency=%d, risk=%d}", urgency, risk);
            strncat(reason, extra, sizeof reason - strlen(reason) - 1);
        }
    }

    printf("{\"backend\":\"c-fallback\",\"choice\":\"");
    json_escape(stdout, choice);
    printf("\",\"confidence\":0.5,\"signals\":{\"urgency\":%d,\"risk\":%d,\"tie\":%d},"
           "\"reason\":\"", urgency, risk, tie);
    json_escape(stdout, reason);
    printf("\",\"note\":\"deterministic heuristic engine compiled from C; "
           "not a neural model; used only when all model backends are down\"}\n");
    return 0;
}
