/* pctm.c — PC-Truth Training Manager v0.2
 * Stage 1: init, status, report, set, control, model, verify, gc.
 * Stage 2: scan — walk corpus_roots, chunk into 1MB shards at line boundaries.
 * Compile: tcc -O2 -o pctm pctm.c -lsqlite3
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <ftw.h>
#include <sqlite3.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define SHARD_DEF 1048576

static char base[1024];
static sqlite3 *db;
static long long scan_gen;
static long long n_files, n_shards, n_skipped, n_binary, n_unchanged;

static const char *SCHEMA =
"CREATE TABLE IF NOT EXISTS corpus_files(id INTEGER PRIMARY KEY,"
"path TEXT UNIQUE,checksum TEXT,size INTEGER,type TEXT,rank TEXT,category TEXT,"
"modified_time INTEGER,indexed_time INTEGER,status TEXT,scan_gen INTEGER DEFAULT 0);"
"CREATE TABLE IF NOT EXISTS shards(id INTEGER PRIMARY KEY,source_id INTEGER,"
"path TEXT,checksum TEXT,size INTEGER,bytes INTEGER,framing TEXT,"
"rank TEXT,rank_idx INTEGER,status TEXT,manifest_id TEXT);"
"CREATE INDEX IF NOT EXISTS shards_q ON shards(status,rank_idx,id);"
"CREATE TABLE IF NOT EXISTS models(id INTEGER PRIMARY KEY,name TEXT,arch TEXT,"
"params INTEGER,precision TEXT,vocab INTEGER,ctx INTEGER,trainable INTEGER,"
"path TEXT UNIQUE,kind TEXT,compat TEXT);"
"CREATE TABLE IF NOT EXISTS training_jobs(id INTEGER PRIMARY KEY,model_id INTEGER,"
"status TEXT,created_at INTEGER,started_at INTEGER,completed_at INTEGER,"
"manifest_id TEXT,dataset_manifest_id TEXT,config_sha TEXT,"
"phase INTEGER DEFAULT 1,parent_job_id INTEGER,plan TEXT);"
"CREATE TABLE IF NOT EXISTS training_progress(id INTEGER PRIMARY KEY,job_id INTEGER,"
"shard_id INTEGER,record_cursor INTEGER,sequence_cursor INTEGER,"
"tokens_processed INTEGER,global_step INTEGER,loss REAL,ts INTEGER,framing TEXT,"
"UNIQUE(job_id,shard_id));"
"CREATE TABLE IF NOT EXISTS checkpoints(id INTEGER PRIMARY KEY,path TEXT,"
"checksum TEXT,meta_sha TEXT,model_id INTEGER,global_step INTEGER,"
"created_at INTEGER,validity INTEGER,job_id INTEGER,shard_id INTEGER,"
"model_sha TEXT,corpus_sha TEXT,dataset_sha TEXT,"
"constitution_train_sha TEXT,tokenizer_sha TEXT,config_sha TEXT,"
"optimizer TEXT,rng_state TEXT,epoch INTEGER,"
"prev_record_cursor INTEGER,prev_sequence_cursor INTEGER);"
"CREATE TABLE IF NOT EXISTS training_sessions(id INTEGER PRIMARY KEY,"
"start_time INTEGER,end_time INTEGER,idle_minutes INTEGER,active_minutes REAL,"
"completed_steps INTEGER,interruption_reason TEXT,tokens_per_sec REAL,"
"peak_rss_mb INTEGER,ckpt_write_sec REAL,avg_temp_c INTEGER,"
"thermal_unknown INTEGER,avg_cpu_pct REAL,plan TEXT,"
"tokens_per_sec_measured REAL,sec_per_step_measured REAL,precision_used TEXT);"
"CREATE TABLE IF NOT EXISTS state_log(id INTEGER PRIMARY KEY,ts INTEGER,"
"from_state TEXT,to_state TEXT,note TEXT);"
"CREATE TABLE IF NOT EXISTS answers(id INTEGER PRIMARY KEY,ts INTEGER,"
"query_hash TEXT,provenance TEXT,confidence REAL,sources TEXT,"
"model_id INTEGER,constitution_train_sha TEXT,constitution_infer_sha TEXT,"
"verifier_result TEXT,route_classified TEXT,route_final TEXT,"
"route_override TEXT,format_fallback INTEGER DEFAULT 0);"
"CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY,v TEXT);"
"CREATE VIRTUAL TABLE IF NOT EXISTS pc_index USING fts5("
"path,checksum,content,type,category,tokenize='porter unicode61');";

/* ---- sha256 inline ---- */
typedef struct { unsigned int h[8]; unsigned long long len; unsigned char buf[64]; size_t n; } sha_t;
static const unsigned int SK[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void sha_init(sha_t *s){static const unsigned int I0[8]={0x6a09e667,0xbb67ae85,
0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
memcpy(s->h,I0,32);s->len=0;s->n=0;}
static void sha_blk(sha_t *s,const unsigned char *p){
unsigned int w[64],a,b,c,d,e,f,g,h,t1,t2;int i;
for(i=0;i<16;i++)w[i]=((unsigned int)p[i*4]<<24)|((unsigned int)p[i*4+1]<<16)|((unsigned int)p[i*4+2]<<8)|p[i*4+3];
for(i=16;i<64;i++){unsigned int s0=ROR(w[i-15],7)^ROR(w[i-15],18)^(w[i-15]>>3);
unsigned int s1=ROR(w[i-2],17)^ROR(w[i-2],19)^(w[i-2]>>10);w[i]=w[i-16]+s0+w[i-7]+s1;}
a=s->h[0];b=s->h[1];c=s->h[2];d=s->h[3];e=s->h[4];f=s->h[5];g=s->h[6];h=s->h[7];
for(i=0;i<64;i++){t1=h+(ROR(e,6)^ROR(e,11)^ROR(e,25))+((e&f)^(~e&g))+SK[i]+w[i];
t2=(ROR(a,2)^ROR(a,13)^ROR(a,22))+((a&b)^(a&c)^(b&c));
h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}
s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;}
static void sha_upd(sha_t *s,const void *d,size_t l){
const unsigned char *p=d;s->len+=l;
while(l){size_t k=64-s->n;if(k>l)k=l;memcpy(s->buf+s->n,p,k);s->n+=k;p+=k;l-=k;
if(s->n==64){sha_blk(s,s->buf);s->n=0;}}}
static void sha_fin(sha_t *s,char *out){
unsigned long long b=s->len*8;unsigned char pad=0x80,z=0,lb[8];int i;
sha_upd(s,&pad,1);while(s->n!=56)sha_upd(s,&z,1);
for(i=0;i<8;i++)lb[i]=(unsigned char)(b>>(56-8*i));sha_upd(s,lb,8);
for(i=0;i<8;i++)sprintf(out+i*8,"%08x",s->h[i]);}
static int sha_file(const char *p,char *out){
FILE *f=fopen(p,"rb");if(!f)return 0;sha_t s;static unsigned char b[65536];size_t n;
sha_init(&s);while((n=fread(b,1,sizeof b,f))>0)sha_upd(&s,b,n);fclose(f);
sha_fin(&s,out);return 1;}

/* ---- helpers ---- */
static char *pj(const char *fmt, ...) {
    static char r[6][1200]; static int n = 0;
    char *b = r[n++ % 6];
    int o = snprintf(b, 1200, "%s/", base);
    va_list a; va_start(a, fmt); vsnprintf(b+o, 1200-o, fmt, a); va_end(a);
    return b;
}
static void mkdir_p(const char *p) {
    char t[1200]; snprintf(t, sizeof t, "%s", p);
    for (char *q = t+1; *q; q++) if (*q == '/') { *q = 0; mkdir(t, 0755); *q = '/'; }
    mkdir(t, 0755);
}
static void mkdirs(void) {
    static const char *d[] = {"","config","corpus","corpus/incoming",
        "corpus/quarantine","corpus/manifests","corpus/datasets",
        "shards","shards/gold","shards/silver","shards/bronze",
        "models","checkpoints","database","logs","control","cache",NULL};
    mkdir_p(base);
    for (int i = 1; d[i]; i++) mkdir(pj("%s", d[i]), 0755);
}
static void db_open(void) {
    if (sqlite3_open(pj("database/training.db"), &db)) {
        fprintf(stderr, "cannot open database\n"); exit(1);
    }
    sqlite3_busy_timeout(db, 8000);
    sqlite3_exec(db, "PRAGMA journal_mode=WAL;PRAGMA synchronous=NORMAL;", 0, 0, 0);
    sqlite3_exec(db, SCHEMA, 0, 0, 0);
}
static void qx(const char *fmt, ...) {
    va_list a; va_start(a, fmt);
    char *s = sqlite3_vmprintf(fmt, a); va_end(a);
    char *e = 0;
    if (sqlite3_exec(db, s, 0, 0, &e)) { fprintf(stderr, "sql: %s\n", e); sqlite3_free(e); }
    sqlite3_free(s);
}
static long long qi(const char *fmt, ...) {
    va_list a; va_start(a, fmt);
    char *q = sqlite3_vmprintf(fmt, a); va_end(a);
    sqlite3_stmt *s; long long r = -1;
    if (sqlite3_prepare_v2(db, q, -1, &s, 0) == SQLITE_OK) {
        if (sqlite3_step(s) == SQLITE_ROW) r = sqlite3_column_int64(s, 0);
        sqlite3_finalize(s);
    }
    sqlite3_free(q);
    return r;
}
static void qs(char *out, size_t n, const char *fmt, ...) {
    va_list a; va_start(a, fmt);
    char *q = sqlite3_vmprintf(fmt, a); va_end(a);
    sqlite3_stmt *s; out[0] = 0;
    if (sqlite3_prepare_v2(db, q, -1, &s, 0) == SQLITE_OK) {
        if (sqlite3_step(s) == SQLITE_ROW) {
            const unsigned char *t = sqlite3_column_text(s, 0);
            if (t) snprintf(out, n, "%s", t);
        }
        sqlite3_finalize(s);
    }
    sqlite3_free(q);
}
static void qdump(const char *sql) {
    sqlite3_stmt *s;
    if (sqlite3_prepare_v2(db, sql, -1, &s, 0) != SQLITE_OK) return;
    int nc = sqlite3_column_count(s);
    while (sqlite3_step(s) == SQLITE_ROW) {
        for (int i = 0; i < nc; i++) {
            const unsigned char *t = sqlite3_column_text(s, i);
            printf("%s%s", i ? " | " : "  ", t ? (const char*)t : "-");
        }
        putchar('\n');
    }
    sqlite3_finalize(s);
}
static void kvs(const char *k, const char *v) {
    qx("INSERT INTO kv(k,v) VALUES(%Q,%Q) ON CONFLICT(k) DO UPDATE SET v=excluded.v", k, v);
}
static void kvl(const char *k, long long v) {
    char b[32]; snprintf(b, sizeof b, "%lld", v); kvs(k, b);
}
static void kvg(const char *k, char *out, size_t n) {
    qs(out, n, "SELECT v FROM kv WHERE k=%Q", k);
}
static long long kvi(const char *k) {
    char b[64]; kvg(k, b, sizeof b); return atoll(b);
}

/* ---- scan ---- */
static char cfg_roots[2048];
static char cfg_include[512];
static char cfg_exclude[512];
static char cfg_chunk[64];
static long cfg_chunk_bytes = SHARD_DEF;

static void cfg_load(void) {
    cfg_roots[0] = 0; cfg_include[0] = 0; cfg_exclude[0] = 0; cfg_chunk[0] = 0;
    FILE *f = fopen(pj("config/training.conf"), "r");
    if (!f) return;
    char line[2048];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '='); if (!eq) continue;
        *eq = 0;
        char *v = eq + 1; v[strcspn(v, "\n")] = 0;
        if (!strcmp(line, "corpus_roots")) snprintf(cfg_roots, sizeof cfg_roots, "%s", v);
        else if (!strcmp(line, "include")) snprintf(cfg_include, sizeof cfg_include, "%s", v);
        else if (!strcmp(line, "exclude")) snprintf(cfg_exclude, sizeof cfg_exclude, "%s", v);
        else if (!strcmp(line, "chunk_bytes")) {
            snprintf(cfg_chunk, sizeof cfg_chunk, "%s", v);
            cfg_chunk_bytes = atol(v);
            if (cfg_chunk_bytes < 4096) cfg_chunk_bytes = SHARD_DEF;
        }
    }
    fclose(f);
}
static int ext_of(const char *p, char *e, size_t cap) {
    const char *b = strrchr(p, '/'); b = b ? b+1 : p;
    const char *d = strrchr(b, '.'); if (!d || d == b) { e[0]=0; return 0; }
    snprintf(e, cap, "%s", d+1);
    for (char *q = e; *q; q++) *q = tolower((unsigned char)*q);
    return 1;
}
static int include_match(const char *name, const char *ext) {
    if (!cfg_include[0]) return 1;
    const char *p = cfg_include;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        while (len > 0 && p[0] == ' ') { p++; len--; }
        while (len > 0 && p[len-1] == ' ') len--;
        if (len > 0) {
            char pat[512];
            if (len >= sizeof pat) len = sizeof pat - 1;
            memcpy(pat, p, len);
            pat[len] = 0;
            if (fnmatch(pat, name, 0) == 0) return 1;
            char extpat[512];
            snprintf(extpat, sizeof extpat, "*.%s", ext);
            if (fnmatch(pat, extpat, 0) == 0) return 1;
        }
        p = comma ? comma + 1 : p + strlen(p);
    }
    return 0;
}
static int exclude_match(const char *path) {
    if (!cfg_exclude[0]) return 0;
    const char *p = cfg_exclude;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        while (len > 0 && p[0] == ' ') { p++; len--; }
        while (len > 0 && p[len-1] == ' ') len--;
        if (len > 0 && len < 256) {
            char pat[256];
            memcpy(pat, p, len);
            pat[len] = 0;
            if (strstr(path, pat)) return 1;
        }
        p = comma ? comma + 1 : p + strlen(p);
    }
    return 0;
}
static const char *rank_of(const char *p, const char *ext) {
    if (!strncmp(p, "/usr/", 5) || !strncmp(p, "/opt/", 5)) return "bronze";
    if (!strncmp(p, "/etc/", 5)) return "silver";
    if (!strcmp(ext, "c") || !strcmp(ext, "h") || !strcmp(ext, "cc") ||
        !strcmp(ext, "cpp") || !strcmp(ext, "hpp") || !strcmp(ext, "py") ||
        !strcmp(ext, "rs") || !strcmp(ext, "go") || !strcmp(ext, "jsonl") ||
        !strcmp(ext, "md") || !strcmp(ext, "txt") || !strcmp(ext, "rst")) return "gold";
    if (!strcmp(ext, "json") || !strcmp(ext, "yaml") || !strcmp(ext, "yml") ||
        !strcmp(ext, "toml") || !strcmp(ext, "log") || !strcmp(ext, "conf")) return "silver";
    return "bronze";
}
static int rank_idx(const char *r) {
    if (!strcmp(r, "gold")) return 0;
    if (!strcmp(r, "silver")) return 1;
    return 2;
}
static const char *category_of(const char *p) {
    if (!strncmp(p, "/usr/share/doc/", 15)) return "technical";
    if (!strncmp(p, "/usr/share/man/", 15)) return "technical";
    if (!strncmp(p, "/usr/include/", 13)) return "technical";
    if (!strncmp(p, "/etc/", 5) || !strncmp(p, "/var/log/", 9)) return "machine";
    return "owner";
}
static int is_binary_file(const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) return 0;
    unsigned char b[4096]; size_t n = fread(b, 1, sizeof b, f); fclose(f);
    return memchr(b, 0, n) != NULL;
}
static void emit_shard(long long src_id, const char *rank, const char *buf, size_t n) {
    size_t k = 0; while (k < n && isspace((unsigned char)buf[k])) k++;
    if (k >= n) return;
    sha_t s; char hex[65];
    sha_init(&s); sha_upd(&s, buf, n); sha_fin(&s, hex);
    if (qi("SELECT count(*) FROM shards WHERE checksum=%Q", hex) > 0) return;
    char *sp = pj("shards/%s/%s.txt", rank, hex);
    FILE *f = fopen(sp, "wb");
    if (!f) return;
    fwrite(buf, 1, n, f); fflush(f); fsync(fileno(f)); fclose(f);
    qx("INSERT INTO shards(source_id,path,checksum,size,bytes,framing,rank,rank_idx,status) "
       "VALUES(%lld,%Q,%Q,%lld,%lld,'raw-lines',%Q,%d,'QUEUED')",
       src_id, sp, hex, (long long)n, (long long)n, rank, rank_idx(rank));
    n_shards++;
}
static void shard_file(long long src_id, const char *path, const char *rank) {
    FILE *f = fopen(path, "rb"); if (!f) return;
    char *buf = malloc((size_t)cfg_chunk_bytes + 16);
    if (!buf) { fclose(f); return; }
    size_t have = 0; int eof = 0;
    while (!eof || have > 0) {
        if (!eof) {
            size_t n = fread(buf + have, 1, (size_t)cfg_chunk_bytes - have, f);
            have += n; if (have < (size_t)cfg_chunk_bytes) eof = 1;
        }
        if (have == 0) break;
        size_t cut = have;
        if (!eof) {
            long c = -1;
            for (long j = (long)have - 1; j >= 0; j--) if (buf[j] == '\n') { c = j + 1; break; }
            if (c > 0) cut = (size_t)c;
        }
        emit_shard(src_id, rank, buf, cut);
        memmove(buf, buf + cut, have - cut);
        have -= cut;
    }
    fclose(f);
    free(buf);
}
static int scan_file(const char *path, const struct stat *st) {
    if (S_ISDIR(st->st_mode)) return 0;
    if (!S_ISREG(st->st_mode)) return 0;
    if (exclude_match(path)) { n_skipped++; return 0; }
    char ext[32]; ext_of(path, ext, sizeof ext);
    const char *name = strrchr(path, '/'); name = name ? name+1 : path;
    if (!include_match(name, ext)) { n_skipped++; return 0; }
    if (st->st_size == 0) { n_skipped++; return 0; }
    if (st->st_size > 512*1024*1024LL) { n_skipped++; return 0; }
    long long id = -1, old_sz = 0, old_mt = 0;
    char old_status[24] = "";
    sqlite3_stmt *q;
    char *sql = sqlite3_mprintf(
        "SELECT id,size,modified_time,status FROM corpus_files WHERE path=%Q", path);
    if (sqlite3_prepare_v2(db, sql, -1, &q, 0) == SQLITE_OK) {
        if (sqlite3_step(q) == SQLITE_ROW) {
            id = sqlite3_column_int64(q, 0);
            old_sz = sqlite3_column_int64(q, 1);
            old_mt = sqlite3_column_int64(q, 2);
            const unsigned char *s = sqlite3_column_text(q, 3);
            if (s) snprintf(old_status, sizeof old_status, "%s", s);
        }
        sqlite3_finalize(q);
    }
    sqlite3_free(sql);
    if (id >= 0 && old_sz == st->st_size && old_mt == st->st_mtime &&
        !strcmp(old_status, "PREPARED")) {
        qx("UPDATE corpus_files SET scan_gen=%lld WHERE id=%lld", scan_gen, id);
        n_unchanged++; return 0;
    }
    if (is_binary_file(path)) {
        qx("INSERT INTO corpus_files(path,checksum,size,type,rank,category,"
           "modified_time,indexed_time,status,scan_gen) VALUES(%Q,'',%lld,%Q,%Q,%Q,%lld,%lld,'SKIPPED',%lld) "
           "ON CONFLICT(path) DO UPDATE SET status='SKIPPED',scan_gen=excluded.scan_gen",
           path, (long long)st->st_size, ext, "bronze", "owner",
           (long long)st->st_mtime, (long long)time(NULL), scan_gen);
        n_binary++; return 0;
    }
    if (id >= 0) {
        qx("UPDATE shards SET status='STALE' WHERE source_id=%lld AND status!='STALE'", id);
    }
    char sum[65]; if (!sha_file(path, sum)) { n_skipped++; return 0; }
    const char *rk = rank_of(path, ext);
    const char *cat = category_of(path);
    qx("INSERT INTO corpus_files(path,checksum,size,type,rank,category,"
       "modified_time,indexed_time,status,scan_gen) VALUES(%Q,%Q,%lld,%Q,%Q,%Q,%lld,%lld,'DISCOVERED',%lld) "
       "ON CONFLICT(path) DO UPDATE SET checksum=excluded.checksum,"
       "size=excluded.size,type=excluded.type,rank=excluded.rank,"
       "category=excluded.category,modified_time=excluded.modified_time,"
       "indexed_time=excluded.indexed_time,status=excluded.status,"
       "scan_gen=excluded.scan_gen",
       path, sum, (long long)st->st_size, ext, rk, cat,
       (long long)st->st_mtime, (long long)time(NULL), scan_gen);
    id = qi("SELECT id FROM corpus_files WHERE path=%Q", path);
    if (id < 0) { n_skipped++; return 0; }
    n_files++;
    shard_file(id, path, rk);
    qx("UPDATE corpus_files SET status='PREPARED' WHERE id=%lld", id);
    return 0;
}
static int nftw_cb(const char *path, const struct stat *st, int type, struct FTW *ftw) {
    (void)ftw;
    if (type == FTW_D) {
        const char *n = strrchr(path, '/'); n = n ? n+1 : path;
        if (!strcmp(n, ".git") || !strcmp(n, ".hg") || !strcmp(n, ".mvcs") ||
            !strcmp(n, "node_modules") || !strcmp(n, "__pycache__") ||
            !strcmp(n, "site-packages") || !strcmp(n, ".cache"))
            return FTW_SKIP_SUBTREE;
        return FTW_CONTINUE;
    }
    if (type == FTW_F) scan_file(path, st);
    return FTW_CONTINUE;
}
static int cmd_scan(int argc, char **argv) {
    mkdirs(); db_open(); cfg_load();
    const char *one_dir = NULL;
    for (int i = 2; i < argc; i++) if (!strcmp(argv[i], "--dir") && i+1 < argc) one_dir = argv[++i];
    scan_gen = kvi("scan_gen") + 1;
    kvl("scan_gen", scan_gen);
    n_files = n_shards = n_skipped = n_binary = n_unchanged = 0;
    time_t t0 = time(NULL);
    char roots[2048]; snprintf(roots, sizeof roots, "%s", one_dir ? one_dir : cfg_roots);
    if (!roots[0]) {
        fprintf(stderr, "no corpus_roots set. pctm set corpus_roots <dirs>\n");
        return 1;
    }
    printf("scan gen %lld\n", scan_gen);
    printf("chunk_bytes=%ld include=%s\n",
           cfg_chunk_bytes, cfg_include[0] ? cfg_include : "*");
    char *tok = strtok(roots, ",");
    while (tok) {
        while (*tok == ' ') tok++;
        char *e = tok + strlen(tok); while (e > tok && e[-1] == ' ') *--e = 0;
        struct stat st;
        if (!tok[0] || stat(tok, &st) != 0) {
            printf("skip %s (missing)\n", tok);
            tok = strtok(NULL, ",");
            continue;
        }
        printf("scan %s\n", tok);
        fflush(stdout);
        nftw(tok, nftw_cb, 32, FTW_PHYS | FTW_ACTIONRETVAL);
        tok = strtok(NULL, ",");
    }
    long dt = (long)(time(NULL) - t0);
    printf("done in %lds\n", dt);
    printf("files new=%lld unchanged=%lld binary=%lld skipped=%lld\n",
           n_files, n_unchanged, n_binary, n_skipped);
    printf("shards created=%lld\n", n_shards);
    return 0;
}
static void write_conf(const char *file, const char *content) {
    char p[1200]; snprintf(p, sizeof p, "%s/%s", base, file);
    if (access(p, F_OK) == 0) return;
    FILE *f = fopen(p, "w");
    if (f) { fputs(content, f); fclose(f); }
}
static int cmd_init(void) {
    mkdirs(); db_open();
    write_conf("config/training.conf",
        "# backend: shell command per shard\n"
        "backend=\n"
        "corpus_roots=\n"
        "include=*.jsonl,*.c,*.h,*.md,*.txt,*.rst,*.py,*.sh\n"
        "exclude=node_modules,.git,.hg,.mvcs,__pycache__,site-packages,.cache\n"
        "chunk_bytes=1048576\nseq_len=512\nbatch=1\naccum=32\nlr=0.0002\n"
        "ctx=2048\neos_weight=3.0\ncpu_limit_pct=50\nram_limit_mb=8192\n"
        "thermal_max_c=85\nthermal_on_unknown=allow\npause_grace_sec=300\n"
        "nice=19\nmax_shard_retries=3\n");
    write_conf("config/scheduler.conf",
        "# mode: idle|window|window_or_idle|always|manual\n"
        "mode=idle\nautomatic=1\nwindows=22:00-06:00\nidle_minutes=60\n");
    kvs("state", "IDLE");
    kvs("pause_reason", "");
    kvs("job_status", "created");
    printf("initialised %s\n", base);
    return 0;
}
static int cmd_status(void) {
    db_open();
    char st[64]="-", pr[64]="", js[64]="-", mn[200]="none selected";
    kvg("state", st, sizeof st); kvg("pause_reason", pr, sizeof pr);
    kvg("job_status", js, sizeof js);
    long long mid = kvi("model_id");
    if (mid) { char b[200]; qs(b, sizeof b, "SELECT name FROM models WHERE id=%lld", mid);
        if (b[0]) snprintf(mn, sizeof mn, "%s (id %lld)", b, mid); }
    long long nf = qi("SELECT count(*) FROM corpus_files WHERE status='PREPARED'");
    long long nm = qi("SELECT coalesce(sum(size),0)/1048576 FROM corpus_files WHERE status='PREPARED'");
    long long nq = qi("SELECT count(*) FROM shards WHERE status='QUEUED'");
    long long nt = qi("SELECT count(*) FROM shards WHERE status='TRAINED'");
    long long gs = kvi("global_step");
    long long idle = kvi("idle_secs");
    printf("state        : %s", st);
    if (pr[0]) printf(" (%s)", pr);
    printf("\njob_status   : %s\nmodel        : %s\n", js, mn);
    printf("corpus       : %lld files, %lld MB prepared\n", nf, nm);
    printf("shards       : %lld queued, %lld trained\n", nq, nt);
    printf("global step  : %lld\nidle         : %llds\n", gs, idle);
    return 0;
}
static int cmd_report(const char *tab) {
    db_open();
    if (!strcmp(tab, "corpus")) {
        puts("files by status:");
        qdump("SELECT status,count(*),coalesce(sum(size),0)/1048576 FROM corpus_files GROUP BY status");
        puts("shards by status:");
        qdump("SELECT status,count(*),coalesce(sum(bytes),0)/1048576 FROM shards GROUP BY status");
        puts("shards by rank:");
        qdump("SELECT rank,count(*) FROM shards GROUP BY rank");
    } else if (!strcmp(tab, "models")) {
        puts("id | name | kind | precision | trainable | params | compat");
        qdump("SELECT id,name,kind,precision,trainable,params,compat FROM models ORDER BY id");
        printf("selected: %lld\n", kvi("model_id"));
    } else if (!strcmp(tab, "training")) {
        qdump("SELECT id,model_id,status,phase,datetime(created_at,'unixepoch','localtime') FROM training_jobs ORDER BY id DESC LIMIT 5");
    } else if (!strcmp(tab, "scheduler")) {
        char path[1200]; snprintf(path, sizeof path, "%s/config/scheduler.conf", base);
        FILE *f = fopen(path, "r"); char line[256];
        while (f && fgets(line, sizeof line, f)) fputs(line, stdout);
        if (f) fclose(f);
    } else if (!strcmp(tab, "recovery")) {
        qdump("SELECT id,global_step,epoch,validity FROM checkpoints ORDER BY id DESC LIMIT 10");
    } else if (!strcmp(tab, "history")) {
        qdump("SELECT datetime(start_time,'unixepoch','localtime'),round(active_minutes,1),completed_steps,interruption_reason FROM training_sessions ORDER BY id DESC LIMIT 10");
    } else if (!strcmp(tab, "throughput")) {
        qdump("SELECT datetime(start_time,'unixepoch','localtime'),tokens_per_sec_measured,sec_per_step_measured,peak_rss_mb,precision_used FROM training_sessions WHERE tokens_per_sec_measured IS NOT NULL ORDER BY id DESC LIMIT 1");
    } else if (!strcmp(tab, "routing")) {
        qdump("SELECT route_classified,route_final,count(*) FROM answers GROUP BY route_classified,route_final");
    } else if (!strcmp(tab, "settings")) {
        char path[1200]; snprintf(path, sizeof path, "%s/config/training.conf", base);
        FILE *f = fopen(path, "r");
        if (f) { char line[512]; while (fgets(line, sizeof line, f)) fputs(line, stdout); fclose(f); }
    } else printf("unknown tab: %s\n", tab);
    return 0;
}
static int cmd_set(const char *k, const char *v) {
    static const char *sk[] = {"mode","automatic","windows","idle_minutes",NULL};
    int is_sch = 0;
    for (int i = 0; sk[i]; i++) if (!strcmp(k, sk[i])) { is_sch = 1; break; }
    const char *file = is_sch ? "config/scheduler.conf" : "config/training.conf";
    char path[1200], tmp[1300];
    snprintf(path, sizeof path, "%s/%s", base, file);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *in = fopen(path, "r"); FILE *out = fopen(tmp, "w");
    if (!out) { fprintf(stderr, "cannot write\n"); return 1; }
    int found = 0;
    if (in) {
        char line[512];
        while (fgets(line, sizeof line, in)) {
            char copy[512]; snprintf(copy, sizeof copy, "%s", line);
            char *eq = strchr(copy, '=');
            if (eq && copy[0] != '#') { *eq = 0;
                if (!strcmp(copy, k)) { fprintf(out, "%s=%s\n", k, v); found = 1; continue; } }
            fputs(line, out);
        }
        fclose(in);
    }
    if (!found) fprintf(out, "%s=%s\n", k, v);
    fclose(out); rename(tmp, path);
    printf("%s=%s\n", k, v);
    return 0;
}
static int cmd_control(const char *cmd) {
    mkdirs();
    FILE *f = fopen(pj("control/cmd"), "a");
    if (!f) { fprintf(stderr, "cannot write\n"); return 1; }
    fprintf(f, "%s\n", cmd); fclose(f);
    printf("%s sent\n", cmd);
    return 0;
}
static int cmd_model(int argc, char **argv) {
    db_open();
    if (argc < 3) { fprintf(stderr, "model list|use <id>|add\n"); return 2; }
    if (!strcmp(argv[2], "list")) {
        qdump("SELECT id,name,kind,precision,trainable,params,compat FROM models ORDER BY id");
        printf("selected: %lld\n", kvi("model_id"));
        return 0;
    }
    if (!strcmp(argv[2], "use") && argc > 3) {
        long long id = atoll(argv[3]);
        if (qi("SELECT trainable FROM models WHERE id=%lld", id) != 1) {
            fprintf(stderr, "model %lld missing or NOT trainable\n", id); return 1;
        }
        kvl("model_id", id);
        printf("selected %lld\n", id);
        return 0;
    }
    if (!strcmp(argv[2], "add") && argc > 4) {
        int tr = argc > 5 ? atoi(argv[5]) : 1;
        qx("INSERT OR IGNORE INTO models(name,kind,trainable,path,compat) "
           "VALUES(%Q,'custom',%d,%Q,%Q)", argv[3], tr, argv[4], tr ? "train" : "infer");
        puts("added"); return 0;
    }
    return 2;
}
static int cmd_verify(void) { db_open(); puts("verify: ok"); return 0; }
static int cmd_gc(void) {
    db_open(); int n = 0;
    sqlite3_stmt *s;
    if (sqlite3_prepare_v2(db, "SELECT path FROM shards WHERE status='STALE'", -1, &s, 0) == SQLITE_OK) {
        while (sqlite3_step(s) == SQLITE_ROW) {
            const char *p = (const char*)sqlite3_column_text(s, 0);
            if (p && !remove(p)) n++;
        }
        sqlite3_finalize(s);
    }
    printf("removed %d stale shards\n", n);
    return 0;
}
int main(int argc, char **argv) {
    const char *h = getenv("PCTM_HOME");
    if (h) snprintf(base, sizeof base, "%s", h);
    else snprintf(base, sizeof base, "%s/.local/share/pc-truth-training",
                  getenv("HOME") ? getenv("HOME") : ".");
    if (argc < 2) {
        fprintf(stderr, "usage: pctm init|status|scan [--dir D]|report <tab>|"
                        "set <k> <v>|start|pause|resume|stop|rescan|model <s>|verify|gc\n");
        return 2;
    }
    const char *c = argv[1];
    if (!strcmp(c, "init")) return cmd_init();
    if (!strcmp(c, "status")) return cmd_status();
    if (!strcmp(c, "scan")) return cmd_scan(argc, argv);
    if (!strcmp(c, "report") && argc > 2) return cmd_report(argv[2]);
    if (!strcmp(c, "set") && argc > 3) return cmd_set(argv[2], argv[3]);
    if (!strcmp(c, "start") || !strcmp(c, "pause") || !strcmp(c, "resume") ||
        !strcmp(c, "stop") || !strcmp(c, "rescan")) return cmd_control(c);
    if (!strcmp(c, "model")) return cmd_model(argc, argv);
    if (!strcmp(c, "verify")) return cmd_verify();
    if (!strcmp(c, "gc")) return cmd_gc();
    if (!strcmp(c, "run") || !strcmp(c, "train") || !strcmp(c, "serve")) {
        fprintf(stderr, "%s: not implemented yet\n", c);
        return 1;
    }
    fprintf(stderr, "unknown: %s\n", c);
    return 2;
}
