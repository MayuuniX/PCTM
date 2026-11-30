/* pctm_gui_full.c — PCTM Dashboard v6 FINAL — 27 tabs, TCC-compatible */
#include <gtk/gtk.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <ctype.h>
#include <signal.h>
#include <sys/wait.h>

static char D_ROOT[512], P_CKPT[600], P_LORA[600], P_LOG[600], P_STOP[600], P_CONST[600], P_INFER[600];
static GtkWidget *G_WIN = NULL;
static GtkNotebook *G_NB = NULL;
static GtkWidget *G_STATUS = NULL;
static GtkCssProvider *G_CSS = NULL;

typedef struct { long shard, off, step; double last_loss; int trainer_live; time_t ckpt_mtime; } LiveState;
static LiveState G;

static GtkWidget *L_STEP, *L_LOSS, *L_SHARD, *L_OFF, *L_TSTATE, *L_SPEED;
static GtkWidget *L_GOLD, *L_SILVER, *L_BRONZE, *L_SCAN, *L_RCHSTS;
static GtkWidget *L_MODEL_SZ, *L_LORA_SZ, *L_LORA_MT;
static GtkWidget *V_ENGINES, *V_RCH, *V_FETCH, *V_INTEL, *V_TOOL, *V_SETTINGS_T, *V_SETTINGS_S;
static GtkWidget *V_CONST_T, *V_CONST_I, *V_PERM, *V_INTERNET, *V_DOCTOR, *V_LOG;
static GtkWidget *V_SCHED, *V_RECOV, *V_HIST, *V_THR, *V_ROUT, *V_RUNTIME, *V_HUNTS, *V_BENCH;
static GtkWidget *E_INTEL_Q, *V_INTEL_RESULT;

static void init_paths(void) {
    const char *h = getenv("HOME"); if (!h) { fprintf(stderr, "HOME not set\n"); exit(1); }
    const char *pc = getenv("PCTM_HOME");
    if (pc && *pc) snprintf(D_ROOT, sizeof D_ROOT, "%s", pc);
    else snprintf(D_ROOT, sizeof D_ROOT, "%s/.local/share/pc-truth-training", h);
    snprintf(P_CKPT,  sizeof P_CKPT,  "%s/train.ckpt", D_ROOT);
    snprintf(P_LORA,  sizeof P_LORA,  "%s/grobe.lora", D_ROOT);
    snprintf(P_LOG,   sizeof P_LOG,   "%s/namek.log",  D_ROOT);
    snprintf(P_STOP,  sizeof P_STOP,  "%s/stop",       D_ROOT);
    snprintf(P_CONST, sizeof P_CONST, "%s/config/constitution.train.txt", D_ROOT);
    snprintf(P_INFER, sizeof P_INFER, "%s/config/constitution.infer.txt", D_ROOT);
}
static void spawn(const char *cmd) {
    if (!cmd) return;
    pid_t p = fork();
    if (p == 0) { setsid(); execl("/bin/sh", "sh", "-c", cmd, (char*)NULL); _exit(127); }
}
static char *run_shell(const char *cmd) {
    if (!cmd) return NULL;
    FILE *p = popen(cmd, "r"); if (!p) return NULL;
    size_t cap = 8192, len = 0;
    char *buf = (char*)malloc(cap); if (!buf) { pclose(p); return NULL; }
    size_t n;
    while ((n = fread(buf + len, 1, cap - len - 1, p)) > 0) {
        len += n;
        if (len >= cap - 1) { size_t nc = cap * 2; char *nb = (char*)realloc(buf, nc); if (!nb) break; buf = nb; cap = nc; }
    }
    pclose(p); buf[len] = 0; return buf;
}
static void set_status(const char *msg) { if (G_STATUS && msg) gtk_label_set_text(GTK_LABEL(G_STATUS), msg); }
static void read_ckpt(void) {
    FILE *f = fopen(P_CKPT, "r"); if (!f) { G.trainer_live = 0; return; }
    char line[256]; long v;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "shard=%ld", &v) == 1) G.shard = v;
        else if (sscanf(line, "off=%ld", &v) == 1) G.off = v;
        else if (sscanf(line, "step=%ld", &v) == 1) G.step = v;
    }
    fclose(f);
    struct stat st;
    if (stat(P_CKPT, &st) == 0) { G.ckpt_mtime = st.st_mtime; G.trainer_live = (time(NULL) - st.st_mtime) < 180; }
}
static void read_loss(void) {
    FILE *f = fopen(P_LOG, "r"); if (!f) return;
    fseek(f, 0, SEEK_END); long sz = ftell(f);
    long start = sz > 8192 ? sz - 8192 : 0; fseek(f, start, SEEK_SET);
    char buf[8193]; size_t n = fread(buf, 1, sizeof buf - 1, f); buf[n] = 0; fclose(f);
    char *p = buf, *last = NULL;
    while ((p = strstr(p, "loss ")) != NULL) { last = p + 5; p += 5; }
    if (last) { double v = atof(last); if (v > 0) G.last_loss = v; }
}
static int count_dir(const char *p) {
    DIR *d = opendir(p); if (!d) return -1;
    int n = 0; struct dirent *e;
    while ((e = readdir(d))) if (e->d_name[0] != '.') n++;
    closedir(d); return n;
}
static int cached_gold = -1, cached_silver = -1, cached_bronze = -1;
static time_t cache_time = 0;
static void refresh_counts_cached(void) {
    time_t now = time(NULL);
    if (cache_time != 0 && now - cache_time < 300) return;
    char p[600];
    snprintf(p, sizeof p, "%s/shards/gold", D_ROOT);   cached_gold = count_dir(p);
    snprintf(p, sizeof p, "%s/shards/silver", D_ROOT); cached_silver = count_dir(p);
    snprintf(p, sizeof p, "%s/shards/bronze", D_ROOT); cached_bronze = count_dir(p);
    cache_time = now;
}
static int scan_alive(void) {
    DIR *d = opendir("/proc"); if (!d) return 0;
    int found = 0; struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] < '1' || e->d_name[0] > '9') continue;
        char p[64], cmd[128] = {0};
        snprintf(p, sizeof p, "/proc/%s/comm", e->d_name);
        FILE *f = fopen(p, "r"); if (!f) continue;
        if (fgets(cmd, sizeof cmd, f) && strstr(cmd, "namek-scan")) found = 1;
        fclose(f); if (found) break;
    }
    closedir(d); return found;
}
static void fmt_size(const char *p, char *out, size_t n) {
    struct stat st;
    if (stat(p, &st) != 0) { snprintf(out, n, "—"); return; }
    double s = (double)st.st_size;
    if (s >= 1e9) snprintf(out, n, "%.1f GB", s / 1e9);
    else if (s >= 1e6) snprintf(out, n, "%.1f MB", s / 1e6);
    else if (s >= 1e3) snprintf(out, n, "%.1f KB", s / 1e3);
    else snprintf(out, n, "%ld B", (long)s);
}
static GtkWidget *mk_label(const char *text) {
    GtkWidget *l = gtk_label_new(text); gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_label_set_selectable(GTK_LABEL(l), TRUE); return l;
}
static GtkWidget *mk_title(const char *text) {
    GtkWidget *l = gtk_label_new(NULL);
    char *esc = g_markup_escape_text(text, -1);
    char buf[512]; snprintf(buf, sizeof buf, "<span size='x-large' weight='bold'>%s</span>", esc);
    gtk_label_set_markup(GTK_LABEL(l), buf); g_free(esc);
    gtk_widget_set_halign(l, GTK_ALIGN_START); return l;
}
static GtkWidget *mk_section(const char *text) {
    GtkWidget *l = gtk_label_new(NULL);
    char *esc = g_markup_escape_text(text, -1);
    char buf[512]; snprintf(buf, sizeof buf, "<span weight='bold' foreground='#58a6ff'>%s</span>", esc);
    gtk_label_set_markup(GTK_LABEL(l), buf); g_free(esc);
    gtk_widget_set_halign(l, GTK_ALIGN_START); gtk_widget_set_margin_top(l, 8); return l;
}
static GtkWidget *mk_big(const char *label, GtkWidget **out) {
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    GtkWidget *l = gtk_label_new(label); gtk_widget_set_halign(l, GTK_ALIGN_START);
    GtkWidget *v = gtk_label_new("—"); gtk_widget_set_halign(v, GTK_ALIGN_START);
    PangoAttrList *al = pango_attr_list_new();
    pango_attr_list_insert(al, pango_attr_scale_new(2.0));
    pango_attr_list_insert(al, pango_attr_weight_new(PANGO_WEIGHT_BOLD));
    gtk_label_set_attributes(GTK_LABEL(v), al); pango_attr_list_unref(al);
    gtk_box_pack_start(GTK_BOX(box), l, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), v, FALSE, FALSE, 0);
    *out = v; return box;
}
static GtkWidget *mk_scroll(int height) {
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    if (height > 0) gtk_widget_set_size_request(sw, -1, height);
    gtk_widget_set_vexpand(sw, TRUE);
    GtkWidget *tv = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(tv), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(sw), tv); return sw;
}
static void set_scroll_text(GtkWidget *sw, const char *text) {
    if (!sw) return;
    GtkWidget *tv = gtk_bin_get_child(GTK_BIN(sw)); if (!tv) return;
    GtkTextBuffer *b = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    gtk_text_buffer_set_text(b, text ? text : "", -1);
}
static void run_to_scroll(GtkWidget *sw, const char *cmd) {
    char *out = run_shell(cmd); set_scroll_text(sw, out ? out : "(no output)"); free(out);
}
static GtkWidget *mk_btn(const char *label, GCallback cb, gpointer data) {
    GtkWidget *b = gtk_button_new_with_label(label);
    g_signal_connect(b, "clicked", cb, data); return b;
}
static GtkWidget *mk_row(void) { return gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6); }
static void show_dialog(const char *title, const char *msg) {
    GtkWidget *d = gtk_message_dialog_new(GTK_WINDOW(G_WIN), GTK_DIALOG_MODAL, GTK_MESSAGE_INFO, GTK_BUTTONS_OK, "%s", title);
    gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(d), "%s", msg);
    gtk_dialog_run(GTK_DIALOG(d)); gtk_widget_destroy(d);
}
static void jump_to(int idx) { if (G_NB) gtk_notebook_set_current_page(G_NB, idx); }

/* THEMES */
static const char *CSS_DARK =
    "window, notebook, notebook stack { background-color: #0d1117; }"
    "notebook header { background-color: #161b22; border-right: 1px solid #30363d; }"
    "notebook header tab { padding: 8px 14px; color: #8b949e; border-bottom: 1px solid #30363d; min-width: 150px; }"
    "notebook header tab:hover { color: #c9d1d9; background-color: #21262d; }"
    "notebook header tab:checked { color: #58a6ff; background-color: #0d1117; border-left: 3px solid #58a6ff; font-weight: bold; }"
    "label { color: #c9d1d9; }"
    "button { background-color: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 12px; border-radius: 4px; }"
    "button:hover { background-color: #30363d; }"
    "entry { background-color: #161b22; color: #c9d1d9; border: 1px solid #30363d; padding: 6px; }"
    "textview { background-color: #0d1117; color: #c9d1d9; font-family: monospace; }";
static const char *CSS_LIGHT =
    "window, notebook, notebook stack { background-color: #ffffff; }"
    "notebook header { background-color: #f3f4f6; border-right: 1px solid #d1d5db; }"
    "notebook header tab { padding: 8px 14px; color: #4b5563; border-bottom: 1px solid #d1d5db; min-width: 150px; }"
    "notebook header tab:checked { color: #1d4ed8; background-color: #ffffff; border-left: 3px solid #1d4ed8; font-weight: bold; }"
    "label { color: #111827; }"
    "button { background-color: #e5e7eb; color: #111827; border: 1px solid #d1d5db; padding: 6px 12px; border-radius: 4px; }"
    "textview { background-color: #ffffff; color: #111827; font-family: monospace; }";
static const char *CSS_SOLAR =
    "window, notebook, notebook stack { background-color: #002b36; }"
    "notebook header { background-color: #073642; border-right: 1px solid #586e75; }"
    "notebook header tab { padding: 8px 14px; color: #93a1a1; border-bottom: 1px solid #586e75; min-width: 150px; }"
    "notebook header tab:checked { color: #268bd2; background-color: #002b36; border-left: 3px solid #268bd2; font-weight: bold; }"
    "label { color: #eee8d5; }"
    "button { background-color: #073642; color: #eee8d5; border: 1px solid #586e75; padding: 6px 12px; border-radius: 4px; }"
    "textview { background-color: #002b36; color: #eee8d5; font-family: monospace; }";
static const char *CSS_CONTRAST =
    "window, notebook, notebook stack { background-color: #000; }"
    "notebook header { background-color: #000; border-right: 2px solid #fff; }"
    "notebook header tab { padding: 8px 14px; color: #fff; border-bottom: 2px solid #fff; min-width: 150px; }"
    "notebook header tab:checked { color: #ff0; background-color: #000; border-left: 4px solid #ff0; font-weight: bold; }"
    "label { color: #fff; }"
    "button { background-color: #000; color: #ff0; border: 2px solid #fff; padding: 6px 12px; }"
    "textview { background-color: #000; color: #0f0; font-family: monospace; }";

static void apply_theme(int which) {
    if (G_CSS) g_object_unref(G_CSS);
    G_CSS = gtk_css_provider_new();
    const char *css = which == 1 ? CSS_LIGHT : which == 2 ? CSS_SOLAR : which == 3 ? CSS_CONTRAST : CSS_DARK;
    gtk_css_provider_load_from_data(G_CSS, css, -1, NULL);
    gtk_style_context_add_provider_for_screen(gdk_screen_get_default(), GTK_STYLE_PROVIDER(G_CSS), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
}

/* FAST TICK */
static void refresh_fast_data(void) {
    read_ckpt(); read_loss();
    char b[256];
    if (L_STEP)  { snprintf(b, sizeof b, "%ld", G.step);  gtk_label_set_text(GTK_LABEL(L_STEP), b); }
    if (L_SHARD) { snprintf(b, sizeof b, "%ld", G.shard); gtk_label_set_text(GTK_LABEL(L_SHARD), b); }
    if (L_OFF)   { snprintf(b, sizeof b, "%ld", G.off);   gtk_label_set_text(GTK_LABEL(L_OFF), b); }
    if (L_LOSS)  { snprintf(b, sizeof b, "%.4f", G.last_loss); gtk_label_set_text(GTK_LABEL(L_LOSS), b); }
    if (L_TSTATE) {
        if (G.trainer_live) gtk_label_set_markup(GTK_LABEL(L_TSTATE), "<span foreground='#22c55e' weight='bold'>● TRAINING</span>");
        else gtk_label_set_markup(GTK_LABEL(L_TSTATE), "<span foreground='#6b7280'>○ idle</span>");
    }
    if (L_SPEED) {
        if (G.trainer_live) { long age = (long)(time(NULL) - G.ckpt_mtime); snprintf(b, sizeof b, "ckpt %lds ago", age); gtk_label_set_text(GTK_LABEL(L_SPEED), b); }
        else gtk_label_set_text(GTK_LABEL(L_SPEED), "—");
    }
    if (G_STATUS) { snprintf(b, sizeof b, "step=%ld  loss=%.4f  shard=%ld", G.step, G.last_loss, G.shard); gtk_label_set_text(GTK_LABEL(G_STATUS), b); }
}
static gboolean tick_fast(gpointer d) { (void)d; refresh_fast_data(); return G_SOURCE_CONTINUE; }

/* SLOW TICK */
static void refresh_slow_data(void) {
    char b[256];
    refresh_counts_cached();
    if (L_GOLD && cached_gold >= 0)   { snprintf(b, sizeof b, "%d", cached_gold);   gtk_label_set_text(GTK_LABEL(L_GOLD),   b); }
    if (L_SILVER && cached_silver >= 0) { snprintf(b, sizeof b, "%d", cached_silver); gtk_label_set_text(GTK_LABEL(L_SILVER), b); }
    if (L_BRONZE && cached_bronze >= 0) { snprintf(b, sizeof b, "%d", cached_bronze); gtk_label_set_text(GTK_LABEL(L_BRONZE), b); }
    int sc = scan_alive();
    if (L_SCAN) { if (sc) gtk_label_set_markup(GTK_LABEL(L_SCAN), "<span foreground='#eab308'>⚙ Scanning</span>"); else gtk_label_set_markup(GTK_LABEL(L_SCAN), "<span foreground='#6b7280'>Scan: idle</span>"); }
    const char *h = getenv("HOME");
    if (L_RCHSTS && h) {
        char rp[600]; snprintf(rp, sizeof rp, "%s/.config/rch/PAUSED_UNTIL", h);
        FILE *f = fopen(rp, "r");
        if (f) { long t = 0; if (fscanf(f, "%ld", &t) == 1) { long dl = t - time(NULL); if (dl > 0) snprintf(b, sizeof b, "<span foreground='#6b7280'>RCH paused %ldd %ldh</span>", dl/86400, (dl%86400)/3600); else snprintf(b, sizeof b, "<span foreground='#22c55e'>RCH active</span>"); gtk_label_set_markup(GTK_LABEL(L_RCHSTS), b); } fclose(f); }
        else gtk_label_set_markup(GTK_LABEL(L_RCHSTS), "<span foreground='#22c55e'>RCH active</span>");
    }
    char sz[64];
    if (L_MODEL_SZ && h) { char mp[600]; snprintf(mp, sizeof mp, "%s/models/smollm2-135m/model.safetensors", h); fmt_size(mp, sz, sizeof sz); gtk_label_set_text(GTK_LABEL(L_MODEL_SZ), sz); }
    if (L_LORA_SZ) { fmt_size(P_LORA, sz, sizeof sz); gtk_label_set_text(GTK_LABEL(L_LORA_SZ), sz); }
    if (L_LORA_MT) { struct stat st; if (stat(P_LORA, &st) == 0) { char t[64]; strftime(t, sizeof t, "%H:%M:%S", localtime(&st.st_mtime)); gtk_label_set_text(GTK_LABEL(L_LORA_MT), t); } }
}
static gboolean tick_slow(gpointer d) { (void)d; refresh_slow_data(); return G_SOURCE_CONTINUE; }

/* TAB 1: DASHBOARD */
static GtkWidget *tab_dashboard(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 16);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    gtk_box_pack_start(GTK_BOX(v), mk_title("PCTM — Training Dashboard"), FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 48); gtk_grid_set_row_spacing(GTK_GRID(g), 20);
    gtk_grid_attach(GTK_GRID(g), mk_big("Step",   &L_STEP),  0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Loss",   &L_LOSS),  1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Shard",  &L_SHARD), 0, 1, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Offset", &L_OFF),   1, 1, 1, 1);
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    GtkWidget *s = mk_row();
    L_TSTATE = gtk_label_new("—"); L_SPEED = gtk_label_new("—");
    gtk_box_pack_start(GTK_BOX(s), L_TSTATE, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(s), L_SPEED,  FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), s, FALSE, FALSE, 0);
    refresh_fast_data(); return v;
}

/* TAB 2: TRAINING */
static void on_start(GtkButton *b, gpointer d) { (void)b;(void)d; unlink(P_STOP); spawn("systemctl --user start pctm-train.service"); set_status("▶ start requested"); }
static void on_pause(GtkButton *b, gpointer d) { (void)b;(void)d; FILE *f = fopen(P_STOP,"w"); if(f) fclose(f); set_status("⏸ pause requested"); }
static void on_stop(GtkButton *b, gpointer d)  { (void)b;(void)d; spawn("systemctl --user stop pctm-train.service; pkill -9 -f grobe_trainer.py"); set_status("⏹ stop requested"); }
static void on_rescan(GtkButton *b, gpointer d) { (void)b;(void)d; char cmd[1024]; snprintf(cmd, sizeof cmd, "pctm scan >> %s 2>&1 &", P_LOG); spawn(cmd); set_status("rescan triggered"); }
static void on_viewlog(GtkButton *b, gpointer d) {
    (void)b;(void)d; FILE *f = fopen(P_LOG, "r"); if (!f || !V_LOG) { set_status("log not found"); return; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); long start = sz > 16384 ? sz - 16384 : 0; fseek(f, start, SEEK_SET);
    char *buf = (char*)malloc(16385); if (!buf) { fclose(f); return; }
    size_t n = fread(buf, 1, 16384, f); buf[n] = 0; fclose(f);
    set_scroll_text(V_LOG, buf); free(buf); set_status("log refreshed");
}
static GtkWidget *tab_training(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Training Control"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("▶ Start",        G_CALLBACK(on_start),    NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("⏸ Pause",        G_CALLBACK(on_pause),    NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("⏹ Stop",         G_CALLBACK(on_stop),     NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ View log",     G_CALLBACK(on_viewlog),  NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔍 Rescan", G_CALLBACK(on_rescan), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_LOG = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_LOG, TRUE, TRUE, 0);
    return v;
}

/* TAB 3: CORPUS */
static GtkWidget *tab_corpus(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Corpus"), FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 48); gtk_grid_set_row_spacing(GTK_GRID(g), 8);
    gtk_grid_attach(GTK_GRID(g), mk_big("Gold",   &L_GOLD),   0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Silver", &L_SILVER), 1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Bronze", &L_BRONZE), 2, 0, 1, 1);
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    L_SCAN   = gtk_label_new("Scan: —"); gtk_widget_set_halign(L_SCAN,   GTK_ALIGN_START);
    L_RCHSTS = gtk_label_new("RCH: —");  gtk_widget_set_halign(L_RCHSTS, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), L_SCAN,   FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), L_RCHSTS, FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔍 Rescan", G_CALLBACK(on_rescan), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    return v;
}

/* TAB 4: MODEL */
static GtkWidget *tab_model(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Model"), FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 16); gtk_grid_set_row_spacing(GTK_GRID(g), 8);
    const char *lbls[] = {"Base model (safetensors)", "grobe.lora (trained)", "LoRA mtime"};
    GtkWidget **handles[] = {&L_MODEL_SZ, &L_LORA_SZ, &L_LORA_MT};
    for (int i = 0; i < 3; i++) {
        GtkWidget *l = gtk_label_new(lbls[i]); gtk_widget_set_halign(l, GTK_ALIGN_START);
        GtkWidget *w = gtk_label_new("—"); gtk_label_set_selectable(GTK_LABEL(w), TRUE); gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(g), l, 0, i, 1, 1);
        gtk_grid_attach(GTK_GRID(g), w, 1, i, 1, 1);
        *handles[i] = w;
    }
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    return v;
}


/* ===================== TAB 5: CHAT — FULL INFERENCE PANEL ===================== */
static GtkWidget *CHAT_MODEL_COMBO = NULL;
static GtkWidget *CHAT_RUNTIME_COMBO = NULL;
static GtkWidget *CHAT_PROMPT_ENTRY = NULL;
static GtkWidget *CHAT_OUTPUT_VIEW = NULL;
static GtkWidget *CHAT_REPORT_VIEW = NULL;
static GtkWidget *CHAT_STATUS_LABEL = NULL;

typedef struct {
    char path[600];
    char label[256];
} ModelEntry;
static ModelEntry CHAT_MODELS[256];
static int CHAT_MODEL_COUNT = 0;

typedef struct {
    char name[64];
    char path[256];
} RuntimeEntry;
static RuntimeEntry CHAT_RUNTIMES[32];
static int CHAT_RUNTIME_COUNT = 0;

static void chat_find_runtimes(void) {
    CHAT_RUNTIME_COUNT = 0;
    const char *runtimes[] = {"namek-chat","sage","sage1","sage11","llamafile","llama-cli","ollama",NULL};
    for (int i = 0; runtimes[i]; i++) {
        char cmd[256], out[512] = "";
        snprintf(cmd, sizeof cmd, "command -v %s 2>/dev/null", runtimes[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
        if (out[0]) {
            snprintf(CHAT_RUNTIMES[CHAT_RUNTIME_COUNT].name, 64, "%s", runtimes[i]);
            snprintf(CHAT_RUNTIMES[CHAT_RUNTIME_COUNT].path, 256, "%s", out);
            CHAT_RUNTIME_COUNT++;
        }
    }
    /* PyTorch via train_env */
    char cmd[512], out[512] = "";
    snprintf(cmd, sizeof cmd, "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch' 2>/dev/null && echo yes");
    FILE *p = popen(cmd, "r");
    if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
    if (out[0]) {
        snprintf(CHAT_RUNTIMES[CHAT_RUNTIME_COUNT].name, 64, "torch (train_env)");
        snprintf(CHAT_RUNTIMES[CHAT_RUNTIME_COUNT].path, 256, "$HOME/train_env/bin/python");
        CHAT_RUNTIME_COUNT++;
    }
}

static int chat_find_models_helper(const char *pattern, const char *label_prefix) {
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "find $HOME/.local/share/pc-truth-training $HOME/models $HOME/Downloads $HOME/GUFF/models $HOME/mayuunix-model-store -maxdepth 4 -type f %s 2>/dev/null | head -50", pattern);
    FILE *p = popen(cmd, "r");
    if (!p) return 0;
    int added = 0;
    char line[600];
    while (fgets(line, sizeof line, p) && CHAT_MODEL_COUNT < 256) {
        line[strcspn(line,"\n")] = 0;
        if (line[0] == 0) continue;
        if (strstr(line, "/.git/")) continue;
        snprintf(CHAT_MODELS[CHAT_MODEL_COUNT].path, 600, "%s", line);
        const char *base = strrchr(line, '/'); base = base ? base+1 : line;
        snprintf(CHAT_MODELS[CHAT_MODEL_COUNT].label, 256, "%s  %s", label_prefix, base);
        CHAT_MODEL_COUNT++;
        added++;
    }
    pclose(p);
    return added;
}

static void chat_scan_models(void) {
    CHAT_MODEL_COUNT = 0;
    chat_find_models_helper("-name '*.lora'",       "LoRA:");
    chat_find_models_helper("-name '*.gguf'",       "GGUF:");
    chat_find_models_helper("-name '*.safetensors'","SF:");
    chat_find_models_helper("-name '*.pt' -o -name '*.pth'", "PT:");
}

static const char *chat_detect_runtime_for(const char *model) {
    if (!model) return NULL;
    const char *ext = strrchr(model, '.');
    if (!ext) return NULL;
    if (!strcmp(ext, ".lora")) return "namek-chat";
    if (!strcmp(ext, ".gguf")) {
        for (int i = 0; i < CHAT_RUNTIME_COUNT; i++) {
            if (!strcmp(CHAT_RUNTIMES[i].name, "llamafile")) return "llamafile";
            if (!strcmp(CHAT_RUNTIMES[i].name, "llama-cli")) return "llama-cli";
            if (!strcmp(CHAT_RUNTIMES[i].name, "sage"))      return "sage";
            if (!strcmp(CHAT_RUNTIMES[i].name, "sage1"))     return "sage1";
        }
        return NULL;
    }
    if (!strcmp(ext, ".safetensors") || !strcmp(ext, ".pt") || !strcmp(ext, ".pth")) {
        for (int i = 0; i < CHAT_RUNTIME_COUNT; i++) {
            if (strstr(CHAT_RUNTIMES[i].name, "torch")) return "torch";
            if (!strcmp(CHAT_RUNTIMES[i].name, "sage")) return "sage";
        }
        return NULL;
    }
    return NULL;
}

static void chat_refresh_models_combo(void) {
    if (!CHAT_MODEL_COMBO) return;
    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(CHAT_MODEL_COMBO));
    for (int i = 0; i < CHAT_MODEL_COUNT; i++) {
        char display[512];
        const char *rt = chat_detect_runtime_for(CHAT_MODELS[i].path);
        snprintf(display, sizeof display, "%s  →  %s", CHAT_MODELS[i].label, rt ? rt : "(no engine)");
        gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(CHAT_MODEL_COMBO), CHAT_MODELS[i].path, display);
    }
    if (CHAT_MODEL_COUNT > 0)
        gtk_combo_box_set_active(GTK_COMBO_BOX(CHAT_MODEL_COMBO), 0);
    if (CHAT_STATUS_LABEL) {
        char buf[128];
        snprintf(buf, sizeof buf, "%d models, %d runtimes", CHAT_MODEL_COUNT, CHAT_RUNTIME_COUNT);
        gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), buf);
    }
}

static void chat_refresh_runtimes_combo(void) {
    if (!CHAT_RUNTIME_COMBO) return;
    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(CHAT_RUNTIME_COMBO));
    for (int i = 0; i < CHAT_RUNTIME_COUNT; i++) {
        char display[512];
        snprintf(display, sizeof display, "%s  (%s)", CHAT_RUNTIMES[i].name, CHAT_RUNTIMES[i].path);
        gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(CHAT_RUNTIME_COMBO), CHAT_RUNTIMES[i].name, display);
    }
    if (CHAT_RUNTIME_COUNT > 0)
        gtk_combo_box_set_active(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO), 0);
}

static void chat_full_scan_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    chat_find_runtimes();
    chat_scan_models();
    chat_refresh_runtimes_combo();
    chat_refresh_models_combo();
    if (CHAT_STATUS_LABEL) {
        char buf[128];
        snprintf(buf, sizeof buf, "✓ scanned: %d models, %d runtimes", CHAT_MODEL_COUNT, CHAT_RUNTIME_COUNT);
        gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), buf);
    }
}

/* Auto-pick runtime when model changes */
static void chat_model_changed_cb(GtkComboBox *combo, gpointer d) {
    (void)d;
    const char *path = gtk_combo_box_get_active_id(GTK_COMBO_BOX(combo));
    if (!path || !CHAT_RUNTIME_COMBO) return;
    const char *rt = chat_detect_runtime_for(path);
    if (!rt) return;
    for (int i = 0; i < CHAT_RUNTIME_COUNT; i++) {
        if (!strcmp(CHAT_RUNTIMES[i].name, rt)) {
            gtk_combo_box_set_active(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO), i);
            if (CHAT_STATUS_LABEL) {
                char buf[256];
                snprintf(buf, sizeof buf, "auto-picked runtime: %s", rt);
                gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), buf);
            }
            break;
        }
    }
}

static void chat_pause_train_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    FILE *f = fopen(P_STOP, "w"); if (f) fclose(f);
    set_status("⏸ training paused for inference");
    if (CHAT_STATUS_LABEL) gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "training paused — inference can run at full speed");
}

static void chat_resume_train_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    unlink(P_STOP);
    spawn("systemctl --user start pctm-train.service");
    set_status("▶ training resumed");
    if (CHAT_STATUS_LABEL) gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "training resumed");
}

static void chat_run_inference_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    if (!CHAT_MODEL_COMBO || !CHAT_RUNTIME_COMBO || !CHAT_PROMPT_ENTRY || !CHAT_OUTPUT_VIEW) return;

    const char *model = gtk_combo_box_get_active_id(GTK_COMBO_BOX(CHAT_MODEL_COMBO));
    const char *rt    = gtk_combo_box_get_active_id(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO));
    const char *prompt = gtk_entry_get_text(GTK_ENTRY(CHAT_PROMPT_ENTRY));

    if (!model) { set_status("select a model first"); return; }
    if (!rt)    { set_status("select a runtime first"); return; }
    if (!prompt || !*prompt) { set_status("enter a prompt"); return; }

    char cmd[2048];
    if (!strcmp(rt, "namek-chat"))
        snprintf(cmd, sizeof cmd, "timeout 120 namek-chat '%s' '%s' 64 2>&1", model, prompt);
    else if (!strcmp(rt, "sage"))
        snprintf(cmd, sizeof cmd, "timeout 120 sage '%s' '%s' 2>&1", model, prompt);
    else if (!strncmp(rt, "sage", 4))
        snprintf(cmd, sizeof cmd, "timeout 120 %s '%s' '%s' 2>&1", rt, model, prompt);
    else if (!strcmp(rt, "llamafile"))
        snprintf(cmd, sizeof cmd, "timeout 120 llamafile --cli -m '%s' -p '%s' -n 64 2>&1", model, prompt);
    else if (!strcmp(rt, "llama-cli"))
        snprintf(cmd, sizeof cmd, "timeout 120 llama-cli -m '%s' -p '%s' -n 64 2>&1", model, prompt);
    else if (!strcmp(rt, "ollama"))
        snprintf(cmd, sizeof cmd, "timeout 120 ollama run \"$(basename '%s' .gguf)\" '%s' 2>&1", model, prompt);
    else if (strstr(rt, "torch"))
        snprintf(cmd, sizeof cmd, "[ -f %s/infer.py ] && timeout 120 $HOME/train_env/bin/python %s/infer.py '%s' '%s' || echo 'torch is plugged but %s/infer.py is missing'", D_ROOT, D_ROOT, model, prompt, D_ROOT);
    else
        snprintf(cmd, sizeof cmd, "echo 'unknown runtime: %s'", rt);

    if (CHAT_STATUS_LABEL) gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "running inference...");
    set_status("generating...");

    char *out = run_shell(cmd);
    set_scroll_text(CHAT_OUTPUT_VIEW, out ? out : "(no output)");
    free(out);

    if (CHAT_STATUS_LABEL) gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "inference complete");
    set_status("inference done");
}

static void chat_save_report_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    if (!CHAT_OUTPUT_VIEW) return;
    GtkWidget *tv = gtk_bin_get_child(GTK_BIN(CHAT_OUTPUT_VIEW));
    if (!tv) return;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    GtkTextIter start, end;
    gtk_text_buffer_get_bounds(buf, &start, &end);
    char *text = gtk_text_buffer_get_text(buf, &start, &end, FALSE);
    time_t now = time(NULL);
    struct tm *tm = localtime(&now);
    char path[600];
    snprintf(path, sizeof path, "%s/chat-report-%04d%02d%02d-%02d%02d%02d.txt",
        D_ROOT, tm->tm_year+1900, tm->tm_mon+1, tm->tm_mday, tm->tm_hour, tm->tm_min, tm->tm_sec);
    FILE *f = fopen(path, "w");
    if (f) { if (text) fputs(text, f); fclose(f); }
    if (text) g_free(text);
    if (CHAT_STATUS_LABEL) {
        char buf2[600];
        snprintf(buf2, sizeof buf2, "report saved: %s", path);
        gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), buf2);
    }
}

static void chat_load_report_list_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    if (!CHAT_REPORT_VIEW) return;
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "ls -lht %s/chat-report-*.txt 2>/dev/null | head -20", D_ROOT);
    run_to_scroll(CHAT_REPORT_VIEW, cmd);
}


/* ===================== ASYNC CHAT TAB ===================== */
typedef struct { char path[600]; char label[256]; } ModelEntry;
typedef struct { char name[64]; char path[256]; } RuntimeEntry;
typedef struct {
    ModelEntry models[256];
    int model_count;
    RuntimeEntry runtimes[32];
    int runtime_count;
} ScanResult;
typedef struct { char cmd[2048]; } InferJob;

static GtkWidget *CHAT_SCAN_BTN = NULL;

/* --- Scanning Thread --- */
static gboolean scan_thread_done(gpointer data) {
    ScanResult *res = (ScanResult*)data;
    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(CHAT_RUNTIME_COMBO));
    for (int i = 0; i < res->runtime_count; i++) {
        char d[512]; snprintf(d, sizeof d, "%s (%s)", res->runtimes[i].name, res->runtimes[i].path);
        gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(CHAT_RUNTIME_COMBO), res->runtimes[i].name, d);
    }
    if (res->runtime_count > 0) gtk_combo_box_set_active(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO), 0);

    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(CHAT_MODEL_COMBO));
    for (int i = 0; i < res->model_count; i++) {
        const char *ext = strrchr(res->models[i].path, '.');
        const char *rt = "no engine";
        if (ext) {
            if (!strcmp(ext, ".lora")) rt = "namek-chat";
            else if (!strcmp(ext, ".gguf")) rt = "llamafile/sage";
            else if (!strcmp(ext, ".safetensors") || !strcmp(ext, ".pt")) rt = "torch/sage";
        }
        char d[512]; snprintf(d, sizeof d, "%s  →  %s", res->models[i].label, rt);
        gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(CHAT_MODEL_COMBO), res->models[i].path, d);
    }
    if (res->model_count > 0) gtk_combo_box_set_active(GTK_COMBO_BOX(CHAT_MODEL_COMBO), 0);

    char st[128]; snprintf(st, sizeof st, "✓ Found %d models, %d runtimes", res->model_count, res->runtime_count);
    gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), st);
    gtk_widget_set_sensitive(CHAT_SCAN_BTN, TRUE);
    free(res);
    return G_SOURCE_REMOVE;
}

static gpointer scan_thread_func(gpointer data) {
    ScanResult *res = (ScanResult*)data;
    const char *h = getenv("HOME"); if (!h) return NULL;

    const char *runtimes[] = {"namek-chat","sage","sage1","sage11","llamafile","llama-cli","ollama",NULL};
    const char *user_dirs[] = {"%s/.local/bin/%s","%s/%s","%s/mayuunix/bin/%s","%s/train_env/bin/%s",NULL};
    for (int i = 0; runtimes[i]; i++) {
        char fp[512] = "";
        for (int d = 0; user_dirs[d]; d++) {
            char p[512]; snprintf(p, sizeof p, user_dirs[d], h, runtimes[i]);
            if (access(p, X_OK) == 0) { snprintf(fp, sizeof fp, "%s", p); break; }
        }
        if (fp[0]) {
            snprintf(res->runtimes[res->runtime_count].name, 64, "%s", runtimes[i]);
            snprintf(res->runtimes[res->runtime_count].path, 256, "%s", fp);
            res->runtime_count++;
        }
    }
    char tp[512]; snprintf(tp, sizeof tp, "%s/train_env/bin/python", h);
    if (access(tp, X_OK) == 0) {
        snprintf(res->runtimes[res->runtime_count].name, 64, "torch (train_env)");
        snprintf(res->runtimes[res->runtime_count].path, 256, "%s", tp);
        res->runtime_count++;
    }

    const char *search_paths[] = {"Downloads",".local/share/pc-truth-training","GUFF/models","mayuunix-model-store","models",NULL};
    for (int i = 0; search_paths[i]; i++) {
        char cmd[1024];
        snprintf(cmd, sizeof cmd, "find %s/%s -maxdepth 4 -type f \\( -name '*.lora' -o -name '*.gguf' -o -name '*.safetensors' -o -name '*.pt' -o -name '*.pth' \\) 2>/dev/null", h, search_paths[i]);
        FILE *p = popen(cmd, "r"); if (!p) continue;
        char line[600];
        while (fgets(line, sizeof line, p) && res->model_count < 256) {
            line[strcspn(line,"\n")] = 0;
            if (!line[0] || strstr(line, "/.git/")) continue;
            int dup = 0;
            for (int j = 0; j < res->model_count; j++) if (!strcmp(res->models[j].path, line)) { dup = 1; break; }
            if (dup) continue;

            snprintf(res->models[res->model_count].path, 600, "%s", line);
            const char *b = strrchr(line, '/'); b = b ? b+1 : line;
            const char *pre = "Model:";
            if (strstr(b, ".lora")) pre = "LoRA:";
            else if (strstr(b, ".gguf")) pre = "GGUF:";
            else if (strstr(b, ".safetensors")) pre = "SF:";
            else if (strstr(b, ".pt") || strstr(b, ".pth")) pre = "PT:";
            snprintf(res->models[res->model_count].label, 256, "%s %s", pre, b);
            res->model_count++;
        }
        pclose(p);
    }
    g_idle_add(scan_thread_done, res);
    return NULL;
}

static void chat_full_scan_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    gtk_widget_set_sensitive(CHAT_SCAN_BTN, FALSE);
    gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "Scanning (background)...");
    ScanResult *res = (ScanResult*)calloc(1, sizeof(ScanResult));
    if (res) g_thread_new("scanner", scan_thread_func, res);
}

/* --- Inference Thread --- */
static gboolean inference_done(gpointer data) {
    char *out = (char*)data;
    set_scroll_text(CHAT_OUTPUT_VIEW, out ? out : "(no output)");
    gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "inference complete");
    set_status("done");
    free(out);
    return G_SOURCE_REMOVE;
}

static gpointer infer_thread_func(gpointer data) {
    InferJob *j = (InferJob*)data;
    char *out = run_shell(j->cmd);
    g_idle_add(inference_done, out);
    free(j);
    return NULL;
}

static void chat_run_inference_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    const char *model = gtk_combo_box_get_active_id(GTK_COMBO_BOX(CHAT_MODEL_COMBO));
    const char *rt = gtk_combo_box_get_active_id(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO));
    const char *prompt = gtk_entry_get_text(GTK_ENTRY(CHAT_PROMPT_ENTRY));
    if (!model || !rt || !prompt || !*prompt) { set_status("fill all fields"); return; }

    char cmd[2048];
    if (!strcmp(rt, "namek-chat")) snprintf(cmd, sizeof cmd, "timeout 120 namek-chat '%s' '%s' 64 2>&1", model, prompt);
    else if (strstr(rt, "torch")) snprintf(cmd, sizeof cmd, "[ -f %s/infer.py ] && $HOME/train_env/bin/python %s/infer.py '%s' '%s' || echo 'missing infer.py'", D_ROOT, D_ROOT, model, prompt);
    else snprintf(cmd, sizeof cmd, "timeout 120 %s '%s' '%s' 2>&1", rt, model, prompt);

    gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "running inference...");
    set_status("generating...");
    InferJob *job = (InferJob*)malloc(sizeof(InferJob));
    snprintf(job->cmd, sizeof job->cmd, "%s", cmd);
    g_thread_new("infer", infer_thread_func, job);
}

/* --- Other Helpers --- */
static void chat_model_changed_cb(GtkComboBox *combo, gpointer d) {
    (void)d;
    const char *path = gtk_combo_box_get_active_id(GTK_COMBO_BOX(combo));
    if (!path || !CHAT_RUNTIME_COMBO) return;
    const char *ext = strrchr(path, '.');
    if (!ext) return;
    const char *trg = NULL;
    if (!strcmp(ext, ".lora")) trg = "namek-chat";
    else if (!strcmp(ext, ".gguf")) trg = "llamafile";
    else if (!strcmp(ext, ".safetensors") || !strcmp(ext, ".pt")) trg = "torch";
    if (!trg) return;

    GtkTreeModel *m = gtk_combo_box_get_model(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO));
    GtkTreeIter it;
    if (gtk_tree_model_get_iter_first(m, &it)) {
        do {
            char *id; gtk_tree_model_get(m, &it, 0, &id, -1);
            if (id && strstr(id, trg)) { gtk_combo_box_set_active_iter(GTK_COMBO_BOX(CHAT_RUNTIME_COMBO), &it); g_free(id); break; }
            g_free(id);
        } while (gtk_tree_model_iter_next(m, &it));
    }
}

static void chat_pause_train_cb(GtkButton *b, gpointer d) { (void)b;(void)d; FILE *f = fopen(P_STOP, "w"); if (f) fclose(f); set_status("paused"); }
static void chat_resume_train_cb(GtkButton *b, gpointer d) { (void)b;(void)d; unlink(P_STOP); spawn("systemctl --user start pctm-train.service"); set_status("resumed"); }

static void chat_save_report_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    GtkWidget *tv = gtk_bin_get_child(GTK_BIN(CHAT_OUTPUT_VIEW));
    if (!tv) return;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    GtkTextIter s, e; gtk_text_buffer_get_bounds(buf, &s, &e);
    char *t = gtk_text_buffer_get_text(buf, &s, &e, FALSE);
    time_t now = time(NULL); struct tm *tm = localtime(&now);
    char path[600]; snprintf(path, sizeof path, "%s/chat-report-%04d%02d%02d-%02d%02d%02d.txt", D_ROOT, tm->tm_year+1900, tm->tm_mon+1, tm->tm_mday, tm->tm_hour, tm->tm_min, tm->tm_sec);
    FILE *f = fopen(path, "w");
    if (f) { if (t) fputs(t, f); fclose(f); }
    if (t) g_free(t);
    gtk_label_set_text(GTK_LABEL(CHAT_STATUS_LABEL), "report saved");
}

static void chat_load_report_list_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    char cmd[1024]; snprintf(cmd, sizeof cmd, "ls -lht %s/chat-report-*.txt 2>/dev/null | head -20", D_ROOT);
    run_to_scroll(CHAT_REPORT_VIEW, cmd);
}

static GtkWidget *tab_chat(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 16);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Chat — inference + reports"), FALSE, FALSE, 0);

    GtkWidget *r0 = mk_row();
    CHAT_SCAN_BTN = mk_btn("🔍 Scan all models + runtimes", G_CALLBACK(chat_full_scan_cb), NULL);
    gtk_box_pack_start(GTK_BOX(r0), CHAT_SCAN_BTN, FALSE, FALSE, 0);
    CHAT_STATUS_LABEL = gtk_label_new("click Scan to detect");
    gtk_widget_set_halign(CHAT_STATUS_LABEL, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(r0), CHAT_STATUS_LABEL, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(v), r0, FALSE, FALSE, 0);

    GtkWidget *r1 = mk_row();
    gtk_box_pack_start(GTK_BOX(r1), gtk_label_new("Model:"), FALSE, FALSE, 0);
    CHAT_MODEL_COMBO = gtk_combo_box_text_new();
    gtk_widget_set_size_request(CHAT_MODEL_COMBO, 400, -1);
    g_signal_connect(CHAT_MODEL_COMBO, "changed", G_CALLBACK(chat_model_changed_cb), NULL);
    gtk_box_pack_start(GTK_BOX(r1), CHAT_MODEL_COMBO, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(r1), gtk_label_new("Runtime:"), FALSE, FALSE, 0);
    CHAT_RUNTIME_COMBO = gtk_combo_box_text_new();
    gtk_widget_set_size_request(CHAT_RUNTIME_COMBO, 200, -1);
    gtk_box_pack_start(GTK_BOX(r1), CHAT_RUNTIME_COMBO, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r1, FALSE, FALSE, 0);

    GtkWidget *r2 = mk_row();
    gtk_box_pack_start(GTK_BOX(r2), mk_btn("⏸ Pause training", G_CALLBACK(chat_pause_train_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), mk_btn("▶ Resume training", G_CALLBACK(chat_resume_train_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r2, FALSE, FALSE, 0);

    GtkWidget *r3 = mk_row();
    CHAT_PROMPT_ENTRY = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(CHAT_PROMPT_ENTRY), "Ask Grobe...");
    gtk_box_pack_start(GTK_BOX(r3), CHAT_PROMPT_ENTRY, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(r3), mk_btn("▶ Run inference", G_CALLBACK(chat_run_inference_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r3, FALSE, FALSE, 0);

    GtkWidget *r4 = mk_row();
    gtk_box_pack_start(GTK_BOX(r4), mk_btn("💾 Save report", G_CALLBACK(chat_save_report_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r4), mk_btn("📄 List reports", G_CALLBACK(chat_load_report_list_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r4, FALSE, FALSE, 0);

    GtkWidget *paned = gtk_paned_new(GTK_ORIENTATION_VERTICAL);
    gtk_widget_set_vexpand(paned, TRUE);
    gtk_box_pack_start(GTK_BOX(v), paned, TRUE, TRUE, 0);
    CHAT_OUTPUT_VIEW = mk_scroll(0);
    CHAT_REPORT_VIEW = mk_scroll(0);
    gtk_paned_pack1(GTK_PANED(paned), CHAT_OUTPUT_VIEW, TRUE, FALSE);
    gtk_paned_pack2(GTK_PANED(paned), CHAT_REPORT_VIEW, TRUE, FALSE);
    gtk_paned_set_position(GTK_PANED(paned), 400);
    return v;
}


/* TAB 6: ENGINES */
static void engines_do_refresh(void) {
    if (!V_ENGINES) return;
    GString *s = g_string_new("Engine                     Status        Version / Path\n");
    g_string_append(s, "─────────────────────────────────────────────────────────────\n");
    const char *eng[] = {"namek-chat","sage","sage1","sage11","llamafile","llama-cli","ollama","pctm","namek-train",NULL};
    for (int i = 0; eng[i]; i++) {
        char cmd[256], out[512] = "";
        snprintf(cmd, sizeof cmd, "command -v %s 2>/dev/null", eng[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")] = 0; pclose(p); }
        g_string_append_printf(s, "%-26s %-13s %s\n", eng[i], out[0] ? "✓ PLUGGED" : "✗ missing", out[0] ? out : "—");
    }
    char cmd[256], out[512] = "";
    snprintf(cmd, sizeof cmd, "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null");
    FILE *p = popen(cmd, "r");
    if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")] = 0; pclose(p); }
    g_string_append_printf(s, "%-26s %-13s %s\n", "torch (train_env)", out[0] ? "✓ PLUGGED" : "✗ missing", out[0] ? out : "—");
    set_scroll_text(V_ENGINES, s->str); g_string_free(s, TRUE);
}
static void engines_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; engines_do_refresh(); }
static gboolean deferred_engines(gpointer d) { (void)d; engines_do_refresh(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_engines(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Engines — plugged status"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(engines_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_ENGINES = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_ENGINES, TRUE, TRUE, 0); return v;
}

/* TAB 7: RCH */
static void rch_do_refresh(void) {
    if (!V_RCH) return;
    GString *s = g_string_new("RCH — Reverse Corpus Harvester\n═══════════════════════════════\n\n");
    FILE *p = popen("pgrep -f rch-harvest >/dev/null 2>&1 && echo RUNNING || echo STOPPED", "r");
    if (p) { char b[64]; if (fgets(b, sizeof b, p)) { b[strcspn(b,"\n")]=0; g_string_append_printf(s, "Process:    %s\n", b); } pclose(p); }
    char cmd[600];
    snprintf(cmd, sizeof cmd, "cat $HOME/.config/rch/PAUSED_UNTIL 2>/dev/null");
    p = popen(cmd, "r");
    if (p) {
        char b[64] = "";
        if (fgets(b, sizeof b, p)) {
            b[strcspn(b,"\n")] = 0;
            if (b[0]) {
                time_t t = (time_t)atol(b); long dl = t - time(NULL);
                char w[64]; strftime(w, sizeof w, "%Y-%m-%d %H:%M", localtime(&t));
                g_string_append_printf(s, "Paused:     %s (in %ldd %ldh)\n", w, dl/86400, (dl%86400)/3600);
            } else g_string_append(s, "Paused:     no\n");
        }
        pclose(p);
    }
    g_string_append(s, "\n── Acquired ──\n");
    p = popen("du -sh $HOME/rch-external-hunt/acquired 2>/dev/null | cut -f1", "r");
    if (p) { char b[64]; if (fgets(b, sizeof b, p)) g_string_append_printf(s, "Total:      %s", b); pclose(p); }
    g_string_append(s, "\n── Per-category (top 15) ──\n");
    p = popen("du -sh $HOME/rch-external-hunt/acquired/*/ 2>/dev/null | sort -h | tail -15", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_RCH, s->str); g_string_free(s, TRUE);
}
static void rch_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; rch_do_refresh(); }
static void rch_pause_cb(GtkButton *b, gpointer d) { (void)b;(void)d; spawn("pkill -TERM -f rch-harvest 2>/dev/null; echo $(( $(date +%s) + 86400 )) > $HOME/.config/rch/PAUSED_UNTIL"); set_status("RCH paused 24h"); rch_do_refresh(); }
static void rch_resume_cb(GtkButton *b, gpointer d) { (void)b;(void)d; spawn("rm -f $HOME/.config/rch/PAUSED_UNTIL; nohup $HOME/rch-harvest-capabilities.sh >/dev/null 2>&1 &"); set_status("RCH resumed"); rch_do_refresh(); }
static gboolean deferred_rch(gpointer d) { (void)d; rch_do_refresh(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_rch(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("RCH — Reverse Corpus Harvester"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh",       G_CALLBACK(rch_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("⏸ Pause 24h",     G_CALLBACK(rch_pause_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("▶ Resume now",    G_CALLBACK(rch_resume_cb),  NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_RCH = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_RCH, TRUE, TRUE, 0); return v;
}

/* TAB 8: FETCH */
static void fetch_do_refresh(void) {
    if (!V_FETCH) return;
    GString *s = g_string_new("External Fetch\n═══════════════\n\n");
    const char *scripts[] = {"rch-harvest-capabilities.sh","rch-download-corpora.sh","rch-download-engineering.sh","rch-download-model-weights.sh","rch-download-reasoning.sh","rch-harvest-model-intelligence.sh",NULL};
    for (int i = 0; scripts[i]; i++) {
        char cmd[512], out[256] = "";
        snprintf(cmd, sizeof cmd, "test -x $HOME/%s && echo present", scripts[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
        g_string_append_printf(s, "  [%s] %s\n", out[0]?"✓":"✗", scripts[i]);
    }
    g_string_append(s, "\n── Running ──\n");
    FILE *p = popen("pgrep -af 'rch-' 2>/dev/null | head -10", "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "  (none)\n"); }
    set_scroll_text(V_FETCH, s->str); g_string_free(s, TRUE);
}
static void fetch_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; fetch_do_refresh(); }
static void fetch_run_cb(GtkButton *b, gpointer d) {
    (void)b; const char *script = (const char *)d; if (!script) return;
    char cmd[1024]; snprintf(cmd, sizeof cmd, "nohup $HOME/%s >> %s 2>&1 &", script, P_LOG); spawn(cmd);
    char msg[256]; snprintf(msg, sizeof msg, "fetch started: %s", script); set_status(msg);
}
static gboolean deferred_fetch(gpointer d) { (void)d; fetch_do_refresh(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_fetch(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("External Fetch — wired to internet"), FALSE, FALSE, 0);
    GtkWidget *r0 = mk_row();
    gtk_box_pack_start(GTK_BOX(r0), mk_btn("↻ Refresh", G_CALLBACK(fetch_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r0, FALSE, FALSE, 0);
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 6); gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    struct { const char *lbl; const char *script; } items[] = {
        {"Capabilities",  "rch-harvest-capabilities.sh"},
        {"Corpora",       "rch-download-corpora.sh"},
        {"Engineering",   "rch-download-engineering.sh"},
        {"Reasoning",     "rch-download-reasoning.sh"},
        {"Model-intel",   "rch-harvest-model-intelligence.sh"},
        {"Model weights", "rch-download-model-weights.sh"},
        {NULL, NULL}
    };
    for (int i = 0; items[i].lbl; i++) {
        GtkWidget *b = mk_btn(items[i].lbl, G_CALLBACK(fetch_run_cb), (gpointer)items[i].script);
        gtk_grid_attach(GTK_GRID(grid), b, i % 3, i / 3, 1, 1);
    }
    gtk_box_pack_start(GTK_BOX(v), grid, FALSE, FALSE, 0);
    V_FETCH = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_FETCH, TRUE, TRUE, 0); return v;
}

/* TAB 9: INTELLIGENCE */
static void intel_do_stats(void) {
    if (!V_INTEL) return;
    GString *s = g_string_new("Intelligence — corpus as knowledge\n\n");
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"SELECT 'corpus_files: ' || COUNT(*) FROM corpus_files; SELECT 'shards: ' || COUNT(*) FROM shards; SELECT 'answers: ' || COUNT(*) FROM answers;\" 2>/dev/null", D_ROOT);
    FILE *p = popen(cmd, "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    g_string_append(s, "\n── Corpus roots ──\n");
    snprintf(cmd, sizeof cmd, "grep corpus_roots %s/config/training.conf 2>/dev/null", D_ROOT);
    p = popen(cmd, "r");
    if (p) { char b[1024]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_INTEL, s->str); g_string_free(s, TRUE);
}
static void intel_stats_cb(GtkButton *b, gpointer d) { (void)b;(void)d; intel_do_stats(); }
static void intel_rebuild_cb(GtkButton *b, gpointer d) { (void)b;(void)d; char cmd[512]; snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"INSERT INTO pc_index(pc_index) VALUES('rebuild');\" 2>&1", D_ROOT); spawn(cmd); set_status("FTS rebuild triggered"); }
static void intel_query_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    if (!E_INTEL_Q || !V_INTEL_RESULT) return;
    const char *q = gtk_entry_get_text(GTK_ENTRY(E_INTEL_Q));
    if (!q || !*q) return;
    char safe[1024]; int j = 0;
    for (int i = 0; q[i] && j < 1000; i++) { if (q[i] == '\'') { safe[j++] = '\''; safe[j++] = '\''; } else safe[j++] = q[i]; }
    safe[j] = 0;
    char cmd[2048]; snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"SELECT path, category FROM pc_index WHERE pc_index MATCH '%s' LIMIT 20;\" 2>&1", D_ROOT, safe);
    run_to_scroll(V_INTEL_RESULT, cmd);
}
static gboolean deferred_intel(gpointer d) { (void)d; intel_do_stats(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_intelligence(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Intelligence — corpus as knowledge"), FALSE, FALSE, 0);
    GtkWidget *r1 = mk_row();
    gtk_box_pack_start(GTK_BOX(r1), mk_btn("↻ Stats",         G_CALLBACK(intel_stats_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), mk_btn("🔨 Rebuild FTS",  G_CALLBACK(intel_rebuild_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r1, FALSE, FALSE, 0);
    GtkWidget *r2 = mk_row();
    E_INTEL_Q = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(E_INTEL_Q), "FTS5 search...");
    gtk_box_pack_start(GTK_BOX(r2), E_INTEL_Q, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(r2), mk_btn("🔍 Search", G_CALLBACK(intel_query_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r2, FALSE, FALSE, 0);
    V_INTEL_RESULT = mk_scroll(100);
    gtk_box_pack_start(GTK_BOX(v), V_INTEL_RESULT, FALSE, FALSE, 0);
    V_INTEL = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_INTEL, TRUE, TRUE, 0); return v;
}

/* TAB 10: TOOLING */
static void tooling_do_verify(void) {
    if (!V_TOOL) return;
    GString *s = g_string_new("MayuuniX tools on this machine\n\n");
    const char *tools[] = {"pctm","namek-chat","namek-train","namek-scan","namek-gui","namek-full-pipeline","namek-backend-detect","namek-rt-detect","sage","sage1","sage11","yuufan-cli","bellows","mxcc","mvcs","mxuti","mxuti-gui","mx-ai-forge","mxf","forger","forkextractor","tinydata-cli","handshake","universal-analyzer","llamafile","llama-cli",NULL};
    for (int i = 0; tools[i]; i++) {
        char cmd[256], out[512] = "";
        snprintf(cmd, sizeof cmd, "command -v %s 2>/dev/null", tools[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
        g_string_append_printf(s, "  [%s] %-24s %s\n", out[0]?"✓":"✗", tools[i], out[0]?out:"—");
    }
    set_scroll_text(V_TOOL, s->str); g_string_free(s, TRUE);
}
static void tooling_verify_cb(GtkButton *b, gpointer d) { (void)b;(void)d; tooling_do_verify(); }
static void tooling_desktop_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    system("for b in pctm-gui namek-gui mx-ai-forge; do [ -x $HOME/.local/bin/$b ] && [ ! -f $HOME/.local/share/applications/$b.desktop ] && printf '[Desktop Entry]\\nType=Application\\nName=%s\\nExec=%s/.local/bin/%s\\nIcon=%s\\nTerminal=false\\nCategories=Development;\\n' $b $HOME $b $b > $HOME/.local/share/applications/$b.desktop; done; update-desktop-database $HOME/.local/share/applications 2>/dev/null");
    set_status("desktop entries installed"); tooling_do_verify();
}
static void tooling_workspace_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    system("mkdir -p $HOME/Desktop; for t in pctm-gui namek-gui mx-ai-forge mxuti-gui; do p=$(command -v $t 2>/dev/null); [ -z \"$p\" ] && [ -x $HOME/.local/bin/$t ] && p=$HOME/.local/bin/$t; [ -n \"$p\" ] && ln -sf $p $HOME/.local/bin/$t; done");
    set_status("workspace symlinks activated");
}
static gboolean deferred_tool(gpointer d) { (void)d; tooling_do_verify(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_tooling(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Tooling — activate workspace"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Verify tools",       G_CALLBACK(tooling_verify_cb),    NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("📁 Install desktop",   G_CALLBACK(tooling_desktop_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔗 Activate workspace", G_CALLBACK(tooling_workspace_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_TOOL = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_TOOL, TRUE, TRUE, 0); return v;
}

/* ===== END PART 1 ===== */

/* TAB 11: SETTINGS */
static void settings_do_load(void) {
    if (!V_SETTINGS_T) return;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "cat %s/config/training.conf 2>/dev/null", D_ROOT);
    run_to_scroll(V_SETTINGS_T, cmd);
    snprintf(cmd, sizeof cmd, "cat %s/config/scheduler.conf 2>/dev/null", D_ROOT);
    run_to_scroll(V_SETTINGS_S, cmd);
}
static void settings_reload_cb(GtkButton *b, gpointer d) { (void)b;(void)d; settings_do_load(); set_status("settings reloaded"); }
static void settings_opendir_cb(GtkButton *b, gpointer d) { (void)b;(void)d; char cmd[512]; snprintf(cmd, sizeof cmd, "xdg-open %s/config 2>/dev/null &", D_ROOT); spawn(cmd); }
static gboolean deferred_settings(gpointer d) { (void)d; settings_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_settings(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Settings"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Reload",              G_CALLBACK(settings_reload_cb),  NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("📁 Open config folder", G_CALLBACK(settings_opendir_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("training.conf"), FALSE, FALSE, 0);
    V_SETTINGS_T = mk_scroll(220); gtk_box_pack_start(GTK_BOX(v), V_SETTINGS_T, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("scheduler.conf"), FALSE, FALSE, 0);
    V_SETTINGS_S = mk_scroll(140); gtk_box_pack_start(GTK_BOX(v), V_SETTINGS_S, FALSE, FALSE, 0); return v;
}

/* TAB 12: CONSTITUTION */
static void const_do_load(void) {
    char cmd[512];
    snprintf(cmd, sizeof cmd, "cat %s 2>/dev/null", P_CONST);
    if (V_CONST_T) run_to_scroll(V_CONST_T, cmd);
    snprintf(cmd, sizeof cmd, "cat %s 2>/dev/null", P_INFER);
    if (V_CONST_I) run_to_scroll(V_CONST_I, cmd);
}
static void const_reload_cb(GtkButton *b, gpointer d) { (void)b;(void)d; const_do_load(); set_status("constitution reloaded"); }
static void const_edit_cb(GtkButton *b, gpointer d) { (void)b;(void)d; char cmd[512]; snprintf(cmd, sizeof cmd, "xdg-open %s/config 2>/dev/null &", D_ROOT); spawn(cmd); }
static gboolean deferred_const(gpointer d) { (void)d; const_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_constitution(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Constitution — identity primers"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Reload",              G_CALLBACK(const_reload_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("📁 Open config folder", G_CALLBACK(const_edit_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("constitution.train.txt"), FALSE, FALSE, 0);
    V_CONST_T = mk_scroll(160); gtk_box_pack_start(GTK_BOX(v), V_CONST_T, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("constitution.infer.txt"), FALSE, FALSE, 0);
    V_CONST_I = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_CONST_I, TRUE, TRUE, 0); return v;
}

/* TAB 13: PERMISSIONS */
static void perms_do_check(void) {
    if (!V_PERM) return;
    GString *s = g_string_new("Permissions\n\nPath                                                R  W  X\n──────────────────────────────────────────────────────────\n");
    const char *h = getenv("HOME"); if (!h) h = ".";
    const char *paths[] = {"", "models/smollm2-135m/model.safetensors", "models/smollm2-135m/vocab.json", "train_env/bin/python", ".local/share/pc-truth-training/grobe.lora", ".local/share/pc-truth-training/train.ckpt", ".local/share/pc-truth-training/namek.log", ".local/share/pc-truth-training/config", ".local/share/pc-truth-training/shards/gold", ".local/share/pc-truth-training/database/training.db", NULL};
    const char *labels[] = {"HOME", "model.safetensors", "vocab.json", "train_env/bin/python", "grobe.lora", "train.ckpt", "namek.log", "config dir", "shards/gold", "training.db", NULL};
    for (int i = 0; labels[i]; i++) {
        char full[600];
        if (i == 0) snprintf(full, sizeof full, "%s", h);
        else snprintf(full, sizeof full, "%s/%s", h, paths[i]);
        struct stat st;
        if (stat(full, &st) != 0) { g_string_append_printf(s, "%-50s  ?  ?  ?   MISSING\n", labels[i]); }
        else { int r = access(full, R_OK)==0, w = access(full, W_OK)==0, x = access(full, X_OK)==0;
            g_string_append_printf(s, "%-50s  %s  %s  %s\n", labels[i], r?"✓":"✗", w?"✓":"·", x?"✓":"·"); }
    }
    set_scroll_text(V_PERM, s->str); g_string_free(s, TRUE);
}
static void perms_check_cb(GtkButton *b, gpointer d) { (void)b;(void)d; perms_do_check(); }
static GtkWidget *tab_permissions(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Permissions"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Re-check", G_CALLBACK(perms_check_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_PERM = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_PERM, TRUE, TRUE, 0);
    perms_do_check(); return v;
}

/* TAB 14: THEMES */
static void theme_cb(GtkButton *b, gpointer d) { (void)b; apply_theme(GPOINTER_TO_INT(d)); }
static GtkWidget *tab_themes(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Themes"), FALSE, FALSE, 0);
    const char *names[] = {"Dark (GitHub)", "Light", "Solarized Dark", "High Contrast"};
    for (int i = 0; i < 4; i++) gtk_box_pack_start(GTK_BOX(v), mk_btn(names[i], G_CALLBACK(theme_cb), GINT_TO_POINTER(i)), FALSE, FALSE, 0);
    return v;
}

/* TAB 15: LANGUAGES */
static void lang_cb(GtkButton *b, gpointer d) {
    (void)b; const char *lang = (const char *)d; if (!lang) return;
    char cmd[512]; snprintf(cmd, sizeof cmd, "mkdir -p $HOME/.config/pctm && echo 'lang=%s' > $HOME/.config/pctm/lang.conf", lang); system(cmd);
    char msg[256]; snprintf(msg, sizeof msg, "Language set to %s.", lang); show_dialog("Language changed", msg);
    char st[128]; snprintf(st, sizeof st, "language: %s", lang); set_status(st);
}
static GtkWidget *tab_languages(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Languages"), FALSE, FALSE, 0);
    const char *langs[] = {"English", "Shona", "Ndebele", "Portuguese", "Swati"};
    for (int i = 0; i < 5; i++) gtk_box_pack_start(GTK_BOX(v), mk_btn(langs[i], G_CALLBACK(lang_cb), (gpointer)langs[i]), FALSE, FALSE, 0);
    return v;
}

/* TAB 16: INTERNET */
static void internet_do_check(void) {
    if (!V_INTERNET) return;
    GString *s = g_string_new("Internet Access\n\n── Connectivity ──\n");
    FILE *p = popen("curl -s -o /dev/null -w 'huggingface.co: HTTP %{http_code} in %{time_total}s\\n' --max-time 5 https://huggingface.co 2>&1", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    p = popen("ping -c 1 -W 2 1.1.1.1 2>&1 | tail -2", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    g_string_append(s, "\n── RCH pause ──\n");
    p = popen("cat $HOME/.config/rch/PAUSED_UNTIL 2>/dev/null", "r");
    if (p) { char b[64]=""; if (fgets(b, sizeof b, p)) { b[strcspn(b,"\n")]=0; if (b[0]) { time_t t=(time_t)atol(b); long dl=t-time(NULL); char w[64]; strftime(w,sizeof w,"%Y-%m-%d %H:%M",localtime(&t)); g_string_append_printf(s,"  resumes: %s (in %ldd %ldh)\n",w,dl/86400,(dl%86400)/3600); } else g_string_append(s,"  no pause set\n"); } pclose(p); }
    set_scroll_text(V_INTERNET, s->str); g_string_free(s, TRUE);
}
static void internet_check_cb(GtkButton *b, gpointer d) { (void)b;(void)d; internet_do_check(); }
static gboolean deferred_internet(gpointer d) { (void)d; internet_do_check(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_internet(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Internet Access"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🌐 Test connectivity", G_CALLBACK(internet_check_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_INTERNET = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_INTERNET, TRUE, TRUE, 0); return v;
}

/* TAB 17: DOCTOR */
static void doctor_do_check(void) {
    if (!V_DOCTOR) return;
    GString *s = g_string_new("PCTM Doctor — Full Health Check\n\n");
    #define CK(nm, cm) do { FILE *p = popen(cm, "r"); char buf[256]=""; if(p){if(fgets(buf,sizeof buf,p))buf[strcspn(buf,"\n")]=0;pclose(p);} g_string_append_printf(s, "  [%s] %-40s %s\n", buf[0]?"✓":"✗", nm, buf); } while(0)
    g_string_append(s, "── Files ──\n");
    CK("model.safetensors", "test -f $HOME/models/smollm2-135m/model.safetensors && echo present");
    CK("vocab.json", "test -f $HOME/models/smollm2-135m/vocab.json && echo present");
    CK("grobe.lora", "test -f $HOME/.local/share/pc-truth-training/grobe.lora && echo present");
    CK("train.ckpt", "test -f $HOME/.local/share/pc-truth-training/train.ckpt && echo present");
    CK("constitution.train", "test -f $HOME/.local/share/pc-truth-training/config/constitution.train.txt && echo present");
    g_string_append(s, "\n── Processes ──\n");
    CK("grobe_trainer.py", "pgrep -f grobe_trainer.py | head -1");
    CK("run-loop.sh", "pgrep -f run-loop.sh | head -1");
    CK("pctm-train.service", "systemctl --user is-active pctm-train.service");
    g_string_append(s, "\n── Tools ──\n");
    CK("pctm", "command -v pctm");
    CK("namek-chat", "command -v namek-chat");
    CK("sage", "command -v sage");
    CK("torch", "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null");
    g_string_append(s, "\n── Resources ──\n");
    CK("RAM free", "free -m | awk '/^Mem:/ {print $7 \" MB\"}'");
    CK("Disk free", "df -h $HOME | tail -1 | awk '{print $4}'");
    CK("CPU temp", "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null | awk '{printf \"%d C\\n\", $1/1000}'");
    CK("Load avg", "awk '{print $1}' /proc/loadavg");
    #undef CK
    set_scroll_text(V_DOCTOR, s->str); g_string_free(s, TRUE);
}
static void doctor_run_cb(GtkButton *b, gpointer d) { (void)b;(void)d; doctor_do_check(); }
static gboolean deferred_doctor(gpointer d) { (void)d; doctor_do_check(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_doctor(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Doctor — full diagnostic"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔧 Run full check", G_CALLBACK(doctor_run_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_DOCTOR = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_DOCTOR, TRUE, TRUE, 0); return v;
}

/* TAB 18: SCHEDULER */
static void sched_do_load(void) {
    if (!V_SCHED) return;
    char cmd[512]; snprintf(cmd, sizeof cmd, "cat %s/config/scheduler.conf 2>/dev/null", D_ROOT);
    run_to_scroll(V_SCHED, cmd);
}
static void sched_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; sched_do_load(); set_status("scheduler reloaded"); }
static void sched_pause_cb(GtkButton *b, gpointer d) { (void)b;(void)d; char cmd[512]; snprintf(cmd, sizeof cmd, "pctm set mode manual 2>/dev/null"); spawn(cmd); set_status("scheduler: manual"); sched_do_load(); }
static void sched_resume_cb(GtkButton *b, gpointer d) { (void)b;(void)d; char cmd[512]; snprintf(cmd, sizeof cmd, "pctm set mode idle 2>/dev/null"); spawn(cmd); set_status("scheduler: idle"); sched_do_load(); }
static gboolean deferred_sched(gpointer d) { (void)d; sched_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_scheduler(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Scheduler"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(sched_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("⏸ Manual",  G_CALLBACK(sched_pause_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("▶ Idle",    G_CALLBACK(sched_resume_cb),  NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_SCHED = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_SCHED, TRUE, TRUE, 0); return v;
}

/* TAB 19: RECOVERY */
static void recov_do_load(void) {
    if (!V_RECOV) return;
    GString *s = g_string_new("Recovery — backups and checkpoints\n\n── Current ckpt ──\n");
    char cmd[512];
    snprintf(cmd, sizeof cmd, "cat %s 2>/dev/null", P_CKPT);
    FILE *p = popen(cmd, "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    g_string_append(s, "\n── Auto-backups (last 10) ──\n");
    snprintf(cmd, sizeof cmd, "ls -lht %s/train.ckpt.auto-* 2>/dev/null | head -10", D_ROOT);
    p = popen(cmd, "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    g_string_append(s, "\n── grobe.lora backups ──\n");
    snprintf(cmd, sizeof cmd, "ls -lht %s/grobe.lora.auto-* 2>/dev/null | head -10", D_ROOT);
    p = popen(cmd, "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_RECOV, s->str); g_string_free(s, TRUE);
}
static void recov_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; recov_do_load(); }
static gboolean deferred_recov(gpointer d) { (void)d; recov_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_recovery(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Recovery — backups"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(recov_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_RECOV = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_RECOV, TRUE, TRUE, 0); return v;
}

/* TAB 20: HISTORY */
static void hist_do_load(void) {
    if (!V_HIST) return;
    GString *s = g_string_new("History — training sessions\n\n");
    char cmd[512];
    snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"SELECT datetime(start_time,'unixepoch','localtime'), round(active_minutes,1), completed_steps, interruption_reason FROM training_sessions ORDER BY id DESC LIMIT 20;\" 2>/dev/null", D_ROOT);
    FILE *p = popen(cmd, "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "(no training sessions recorded yet)\n"); }
    set_scroll_text(V_HIST, s->str); g_string_free(s, TRUE);
}
static void hist_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; hist_do_load(); }
static gboolean deferred_hist(gpointer d) { (void)d; hist_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_history(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("History — training sessions"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(hist_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_HIST = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_HIST, TRUE, TRUE, 0); return v;
}

/* ===== END PART 2 ===== */

/* TAB 21: THROUGHPUT */
static void thr_do_load(void) {
    if (!V_THR) return;
    GString *s = g_string_new("Throughput — training speed metrics\n\n");
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"SELECT datetime(start_time,'unixepoch','localtime'), round(tokens_per_sec_measured,2), round(sec_per_step_measured,3), peak_rss_mb, precision_used FROM training_sessions WHERE tokens_per_sec_measured IS NOT NULL ORDER BY id DESC LIMIT 1;\" 2>/dev/null", D_ROOT);
    FILE *p = popen(cmd, "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "(no throughput recorded yet)\n"); }
    g_string_append(s, "\n── Recent loss trend ──\n");
    snprintf(cmd, sizeof cmd, "grep loss %s 2>/dev/null | tail -20", P_LOG);
    p = popen(cmd, "r");
    if (p) { char b[512]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_THR, s->str); g_string_free(s, TRUE);
}
static void thr_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; thr_do_load(); }
static gboolean deferred_thr(gpointer d) { (void)d; thr_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_throughput(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Throughput — speed metrics"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(thr_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_THR = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_THR, TRUE, TRUE, 0); return v;
}

/* TAB 22: ROUTING */
static void rout_do_load(void) {
    if (!V_ROUT) return;
    GString *s = g_string_new("Routing — inference answer routing\n\n");
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"SELECT route_classified, route_final, COUNT(*) FROM answers GROUP BY route_classified, route_final;\" 2>/dev/null", D_ROOT);
    FILE *p = popen(cmd, "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "(no answers recorded yet — inference not run)\n"); }
    g_string_append(s, "\n── Inference tools ──\n");
    p = popen("pgrep -af namek-chat 2>/dev/null | head -5", "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "  (none running)\n"); }
    set_scroll_text(V_ROUT, s->str); g_string_free(s, TRUE);
}
static void rout_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; rout_do_load(); }
static gboolean deferred_rout(gpointer d) { (void)d; rout_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_routing(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Routing — inference answers"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(rout_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_ROUT = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_ROUT, TRUE, TRUE, 0); return v;
}

/* TAB 23: LOGS */
static void logs_do_load(void) {
    if (!V_LOG) return;
    FILE *f = fopen(P_LOG, "r");
    if (!f) { set_scroll_text(V_LOG, "(log not found)"); return; }
    fseek(f, 0, SEEK_END); long sz = ftell(f);
    long start = sz > 32768 ? sz - 32768 : 0; fseek(f, start, SEEK_SET);
    char *buf = (char*)malloc(32769); if (!buf) { fclose(f); return; }
    size_t n = fread(buf, 1, 32768, f); buf[n] = 0; fclose(f);
    set_scroll_text(V_LOG, buf); free(buf); set_status("log loaded");
}
static void logs_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; logs_do_load(); }
static void logs_clear_cb(GtkButton *b, gpointer d) { (void)b;(void)d; FILE *f = fopen(P_LOG, "w"); if(f) fclose(f); set_scroll_text(V_LOG, "(log cleared)"); set_status("log cleared"); }
static gboolean deferred_logs(gpointer d) { (void)d; logs_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_logs(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Logs — namek.log"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(logs_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🗑 Clear",   G_CALLBACK(logs_clear_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_LOG = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_LOG, TRUE, TRUE, 0); return v;
}

/* TAB 24: RUNTIME */
static void runtime_do_load(void) {
    if (!V_RUNTIME) return;
    GString *s = g_string_new("Runtime — inference runtimes available\n\n");
    const char *runtimes[] = {"namek-chat","sage","sage1","sage11","llamafile","llama-cli","ollama",NULL};
    for (int i = 0; runtimes[i]; i++) {
        char cmd[256], out[512] = "";
        snprintf(cmd, sizeof cmd, "command -v %s 2>/dev/null", runtimes[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
        g_string_append_printf(s, "  [%s] %-14s %s\n", out[0]?"✓":"✗", runtimes[i], out[0]?out:"(not installed)");
    }
    g_string_append(s, "\n── Active inference process ──\n");
    FILE *p = popen("pgrep -af 'namek-chat\\|llama-cli\\|sage ' 2>/dev/null | head -5", "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "  (none)\n"); }
    set_scroll_text(V_RUNTIME, s->str); g_string_free(s, TRUE);
}
static void runtime_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; runtime_do_load(); }
static gboolean deferred_runtime(gpointer d) { (void)d; runtime_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_runtime(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Runtime — inference runtimes"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(runtime_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_RUNTIME = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_RUNTIME, TRUE, TRUE, 0); return v;
}

/* TAB 25: HUNTS */
static void hunts_do_load(void) {
    if (!V_HUNTS) return;
    GString *s = g_string_new("Hunts — RCH activity timeline\n\n");
    g_string_append(s, "── Recent harvest scripts ──\n");
    FILE *p = popen("ls -lht $HOME/rch-*.sh 2>/dev/null | head -10", "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "  (none)\n"); }
    g_string_append(s, "\n── Current pauses ──\n");
    p = popen("cat $HOME/.config/rch/PAUSED_UNTIL 2>/dev/null", "r");
    if (p) {
        char b[64] = "";
        if (fgets(b, sizeof b, p)) {
            b[strcspn(b,"\n")] = 0;
            if (b[0]) { time_t t = (time_t)atol(b); long dl = t - time(NULL); char w[64]; strftime(w,sizeof w,"%Y-%m-%d %H:%M",localtime(&t)); g_string_append_printf(s, "  resumes: %s (in %ldd %ldh)\n", w, dl/86400, (dl%86400)/3600); }
            else g_string_append(s, "  no pause set\n");
        }
        pclose(p);
    }
    g_string_append(s, "\n── Discovered sources ──\n");
    p = popen("ls $HOME/rch-external-hunt/acquired 2>/dev/null | head -20", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_HUNTS, s->str); g_string_free(s, TRUE);
}
static void hunts_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; hunts_do_load(); }
static gboolean deferred_hunts(gpointer d) { (void)d; hunts_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_hunts(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Hunts — RCH activity"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Refresh", G_CALLBACK(hunts_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_HUNTS = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_HUNTS, TRUE, TRUE, 0); return v;
}

/* TAB 26: BENCHMARK */
static void bench_do_load(void) {
    if (!V_BENCH) return;
    GString *s = g_string_new("Benchmark — quick system + model check\n\n");
    #define BN(nm, cm) do { FILE *p = popen(cm, "r"); char buf[512]=""; if(p){if(fgets(buf,sizeof buf,p))buf[strcspn(buf,"\n")]=0;pclose(p);} g_string_append_printf(s, "  %-24s %s\n", nm, buf); } while(0)
    BN("CPU cores",     "nproc");
    BN("CPU model",     "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs");
    BN("CPU flags",     "grep -m1 flags /proc/cpuinfo | grep -oE 'sse4_2|avx2|avx|fma' | tr '\\n' ' '");
    BN("Torch version", "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null");
    BN("Torch threads", "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.get_num_threads())' 2>/dev/null");
    BN("Torch backend", "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.backends.cpu.get_cpu_capability())' 2>/dev/null");
    BN("Model size",    "du -sh $HOME/models/smollm2-135m 2>/dev/null | cut -f1");
    BN("LoRA size",     "du -sh $HOME/.local/share/pc-truth-training/grobe.lora 2>/dev/null | cut -f1");
    BN("Memory total",  "free -m | awk '/^Mem:/ {print $2 \" MB\"}'");
    BN("Memory used",   "free -m | awk '/^Mem:/ {print $3 \" MB\"}'");
    BN("Disk free",     "df -h $HOME | tail -1 | awk '{print $4}'");
    BN("CPU temp",      "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null | awk '{printf \"%d C\", $1/1000}'");
    BN("Uptime",        "uptime -p");
    #undef BN
    set_scroll_text(V_BENCH, s->str); g_string_free(s, TRUE);
}
static void bench_run_cb(GtkButton *b, gpointer d) { (void)b;(void)d; bench_do_load(); }
static gboolean deferred_bench(gpointer d) { (void)d; bench_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_benchmark(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Benchmark — system + model check"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Run benchmark", G_CALLBACK(bench_run_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_BENCH = mk_scroll(0); gtk_box_pack_start(GTK_BOX(v), V_BENCH, TRUE, TRUE, 0); return v;
}

/* TAB 27: ABOUT */
static GtkWidget *tab_about(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    GtkWidget *sw = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    GtkWidget *box = gtk_bin_get_child(GTK_BIN(sw));
    GtkWidget *inner = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(inner), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(inner), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(inner), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(box), inner);
    const char *about_text =
"NAMEK — Neural Architecture for Model Education, Knowledge and Training\n"
"Version: 6.0 (PCTM UI FINAL — 27 tabs)\n"
"Licence: MXFDL-1.0 (MayuuniX Free Development Licence)\n"
"Built by Mayuu Fidelis Mthethwa, South Africa.\n"
"Runs on 2010 Intel i3-380M (Westmere, SSE4.2, no AVX).\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"WHAT THIS APP IS\n"
"═══════════════════════════════════════════════════════════════════════\n"
"PCTM (PC-Truth) is the training dashboard for NAMEK.\n"
"It shows live training state, controls the trainer, manages corpus,\n"
"checks engines, edits settings, runs diagnostics.\n"
"It does NOT train — grobe_trainer.py does.\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"ARCHITECTURE\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  pctm-train.service → run-loop.sh → grobe_trainer.py\n"
"      ↓\n"
"  grobe_trainer.py reads shards/gold, writes grobe.lora\n"
"      ↓\n"
"  namek-chat loads grobe.lora, produces text\n"
"\n"
"  pctm scan             → corpus_roots to shards\n"
"  pctm-watcher.service  → inotify, auto-scan on new files\n"
"  sync-db.sh            → train.ckpt to training.db\n"
"  RCH                   → external corpus (paused)\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"DEPENDENCIES\n"
"═══════════════════════════════════════════════════════════════════════\n"
"REQUIRED:\n"
"  tcc or gcc, pkg-config, libgtk-3-dev\n"
"  libsqlite3-dev\n"
"  python3, ~/train_env/ (torch, transformers, safetensors)\n"
"  inotify-tools\n"
"\n"
"OPTIONAL:\n"
"  tesseract-ocr, pdftotext, pdfimages\n"
"  7z, unzip, dpkg-deb\n"
"  wmctrl, xdotool, xprintidle\n"
"  curl, ping\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"27 TABS\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  1. Dashboard      live step/loss/shard/offset\n"
"  2. Training       Start/Pause/Stop/View log/Rescan\n"
"  3. Corpus         shard counts, RCH status\n"
"  4. Model          base model + grobe.lora verification\n"
"  5. Chat           inference test placeholder\n"
"  6. Engines        Y/N per engine\n"
"  7. RCH            pause 24h / resume / provenance\n"
"  8. Fetch          6 RCH fetch scripts\n"
"  9. Intelligence   FTS5 corpus search (RAG)\n"
" 10. Tooling        verify tools, install desktop, activate\n"
" 11. Settings       training.conf + scheduler.conf\n"
" 12. Constitution   identity primers\n"
" 13. Permissions    R/W/X matrix\n"
" 14. Themes         4 themes\n"
" 15. Languages      5 African + English\n"
" 16. Internet       connectivity + RCH pause\n"
" 17. Doctor         16 automated health checks\n"
" 18. Scheduler      scheduler.conf controls\n"
" 19. Recovery       checkpoints + auto-backups\n"
" 20. History        training_sessions table\n"
" 21. Throughput     tokens/sec, steps/min\n"
" 22. Routing        answers table analysis\n"
" 23. Logs           namek.log viewer + clear\n"
" 24. Runtime        inference runtimes\n"
" 25. Hunts          RCH activity timeline\n"
" 26. Benchmark      full system check\n"
" 27. About          this\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"BATTLE SCARS (what NOT to do)\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  • Never -ffast-math (NaN in backprop)\n"
"  • Never prepend constitution per-line (wastes gradients)\n"
"  • Never pkill -f <pattern> (kills invoking shell)\n"
"  • Never touch ~/models/smollm2-135m/\n"
"  • Never rm shards/gold.before-* (backups)\n"
"  • Never use g_idle_add with wrong signature (GTK UB)\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"VERSIONS\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  PCTM/NAMEK      v6.0 (2026-11-11)\n"
"  Licence         MXFDL-1.0\n"
"  CPU             Intel Core i3-380M (Westmere, SSE4.2, no AVX)\n"
"  PyTorch         2.15.0+cpu\n"
"  Base model      SmolLM2-135M\n"
"  LoRA rank       32 (q_proj + v_proj)\n"
"  SEQ             32\n"
"  BATCH           4\n"
"  LR              0.0001\n";
    GtkTextBuffer *tb = gtk_text_view_get_buffer(GTK_TEXT_VIEW(inner));
    gtk_text_buffer_set_text(tb, about_text, -1);
    return v;
}

static void on_switch_page(GtkNotebook *nb, GtkWidget *page, guint idx, gpointer d);
static gboolean deferred_slow_first(gpointer d);
static gboolean on_switch_page_deferred(gpointer d) {
    int idx = GPOINTER_TO_INT(d);
    switch (idx) {
        case 5:  engines_do_refresh(); break;
        case 6:  rch_do_refresh();     break;
        case 7:  fetch_do_refresh();   break;
        case 8:  intel_do_stats();     break;
        case 9:  tooling_do_verify();  break;
        case 10: settings_do_load();   break;
        case 11: const_do_load();      break;
        case 15: internet_do_check();  break;
        case 16: doctor_do_check();    break;
        case 17: sched_do_load();      break;
        case 18: recov_do_load();      break;
        case 19: hist_do_load();       break;
        case 20: thr_do_load();        break;
        case 21: rout_do_load();       break;
        case 22: logs_do_load();       break;
        case 23: runtime_do_load();    break;
        case 24: hunts_do_load();      break;
        case 25: bench_do_load();      break;
    }
    return G_SOURCE_REMOVE;
}
static void on_switch_page(GtkNotebook *nb, GtkWidget *page, guint idx, gpointer d) {
    (void)nb; (void)page; (void)d;
    static gboolean loaded[32] = {0};
    if (idx >= 32 || loaded[idx]) return;
    loaded[idx] = 1;
    g_idle_add(on_switch_page_deferred, GINT_TO_POINTER(idx));
}
static gboolean deferred_slow_first(gpointer d) { (void)d; refresh_slow_data(); return G_SOURCE_REMOVE; }

/* QUICK JUMP */
static void qj_const(GtkButton *b, gpointer d)  { (void)b;(void)d; jump_to(11); }
static void qj_rch(GtkButton *b, gpointer d)    { (void)b;(void)d; jump_to(6);  }
static void qj_logs(GtkButton *b, gpointer d)   { (void)b;(void)d; jump_to(22); }
static void qj_doctor(GtkButton *b, gpointer d) { (void)b;(void)d; jump_to(16); }
static void qj_settings(GtkButton *b, gpointer d) { (void)b;(void)d; jump_to(10); }

/* ACTIVATE */
static void on_activate(GtkApplication *app, gpointer ud) {
    fprintf(stderr, "A1: activate start\n"); fflush(stderr);
    (void)ud;
    G_WIN = gtk_application_window_new(app);
    fprintf(stderr, "A2: window created %p\n", (void*)G_WIN); fflush(stderr);
    gtk_window_set_title(GTK_WINDOW(G_WIN), "PCTM — Training");
    fprintf(stderr, "A3: title set\n"); fflush(stderr);
    gtk_window_set_default_size(GTK_WINDOW(G_WIN), 1100, 760);
    gtk_window_set_position(GTK_WINDOW(G_WIN), GTK_WIN_POS_CENTER);
    GtkWidget *vb = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(GTK_CONTAINER(G_WIN), vb);
    GtkWidget *hdr = mk_row();
    gtk_widget_set_margin_start(hdr, 12); gtk_widget_set_margin_end(hdr, 12);
    gtk_widget_set_margin_top(hdr, 6); gtk_widget_set_margin_bottom(hdr, 6);
    GtkWidget *hl = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(hl), "<b>PCTM — Training</b>   <span foreground='#6b7280'>v6 · 27 tabs</span>");
    gtk_widget_set_halign(hl, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(hdr), hl, TRUE, TRUE, 0);
    GtkWidget *bexit = mk_btn("✕ Exit", G_CALLBACK(gtk_window_close), G_WIN);
    gtk_box_pack_end(GTK_BOX(hdr), bexit, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(vb), hdr, FALSE, FALSE, 0);
    G_NB = GTK_NOTEBOOK(gtk_notebook_new());
    fprintf(stderr, "A4: notebook created %p\n", (void*)G_NB); fflush(stderr);
    gtk_notebook_set_tab_pos(G_NB, GTK_POS_LEFT);
    gtk_notebook_set_scrollable(G_NB, TRUE);
    gtk_box_pack_start(GTK_BOX(vb), GTK_WIDGET(G_NB), TRUE, TRUE, 0);
    fprintf(stderr, "A5: tabs array about to iterate\n"); fflush(stderr);
    struct { const char *name; GtkWidget *(*fn)(void); } tabs[] = {
        {"Dashboard",    tab_dashboard},
        {"Training",     tab_training},
        {"Corpus",       tab_corpus},
        {"Model",        tab_model},
        {"Chat",         tab_chat},
        {"Engines",      tab_engines},
        {"RCH",          tab_rch},
        {"Fetch",        tab_fetch},
        {"Intelligence", tab_intelligence},
        {"Tooling",      tab_tooling},
        {"Settings",     tab_settings},
        {"Constitution", tab_constitution},
        {"Permissions",  tab_permissions},
        {"Themes",       tab_themes},
        {"Languages",    tab_languages},
        {"Internet",     tab_internet},
        {"Doctor",       tab_doctor},
        {"Scheduler",    tab_scheduler},
        {"Recovery",     tab_recovery},
        {"History",      tab_history},
        {"Throughput",   tab_throughput},
        {"Routing",      tab_routing},
        {"Logs",         tab_logs},
        {"Runtime",      tab_runtime},
        {"Hunts",        tab_hunts},
        {"Benchmark",    tab_benchmark},
        {"About",        tab_about},
        {NULL, NULL}
    };
    for (int i = 0; tabs[i].name; i++) {
        fprintf(stderr, "A6.%d: calling %s\n", i, tabs[i].name); fflush(stderr);
        GtkWidget *page = tabs[i].fn();
        fprintf(stderr, "A6.%d: %s returned %p\n", i, tabs[i].name, (void*)page); fflush(stderr);
        if (page) gtk_notebook_append_page(G_NB, page, gtk_label_new(tabs[i].name));
    }
    GtkWidget *sbar = mk_row();
    gtk_widget_set_margin_start(sbar, 8); gtk_widget_set_margin_end(sbar, 8);
    gtk_widget_set_margin_top(sbar, 4); gtk_widget_set_margin_bottom(sbar, 4);
    gtk_box_pack_start(GTK_BOX(sbar), mk_btn("Constitution", G_CALLBACK(qj_const),    NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(sbar), mk_btn("RCH",          G_CALLBACK(qj_rch),      NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(sbar), mk_btn("Logs",         G_CALLBACK(qj_logs),     NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(sbar), mk_btn("Doctor",       G_CALLBACK(qj_doctor),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(sbar), mk_btn("Settings",     G_CALLBACK(qj_settings), NULL), FALSE, FALSE, 0);
    G_STATUS = gtk_label_new("ready");
    gtk_widget_set_halign(G_STATUS, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(sbar), G_STATUS, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(vb), sbar, FALSE, FALSE, 0);
    fprintf(stderr, "A7: about to apply theme\n"); fflush(stderr);
    /* apply_theme(0);  -- DISABLED FOR TEST */
    fprintf(stderr, "A8: theme applied\n"); fflush(stderr);
    gtk_widget_set_hexpand(GTK_WIDGET(G_NB), TRUE);
    gtk_widget_set_vexpand(GTK_WIDGET(G_NB), TRUE);
    gtk_widget_show_all(GTK_WIDGET(G_NB));
    gtk_widget_show_all(vb);
    fprintf(stderr, "A9: about to show_all\n"); fflush(stderr);
    gtk_widget_show_all(G_WIN);
    fprintf(stderr, "A10: show_all done\n"); fflush(stderr);
    gtk_widget_queue_draw(G_WIN);
    refresh_fast_data();
    g_timeout_add_seconds(2,  tick_fast, NULL);
    g_timeout_add_seconds(60, tick_slow, NULL);
}

int main(int argc, char **argv) {
    init_paths();
    GtkApplication *app = gtk_application_new("org.mayuunix.PCTM", G_APPLICATION_NON_UNIQUE);
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), NULL);
    int s = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return s;
}
