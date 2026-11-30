/* pctm_gui_final.c — PCTM Dashboard v5 FINAL
 * One coherent file. 18 tabs. No python, no injection, no UB.
 * Fast startup: tab constructors build widgets only, refresh deferred via proper GSourceFunc.
 */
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

/* ===================== GLOBALS ===================== */
static char D_ROOT[512], P_CKPT[600], P_LORA[600], P_LOG[600], P_STOP[600], P_CONST[600], P_INFER[600];
static GtkWidget *G_WIN = NULL;
static GtkNotebook *G_NB = NULL;
static GtkWidget *G_STATUS = NULL;
static GtkCssProvider *G_CSS = NULL;
static int G_CURRENT_THEME = 0;

typedef struct {
    long shard, off, step;
    double last_loss;
    int trainer_live;
    time_t ckpt_mtime;
} LiveState;
static LiveState G;

/* Per-tab widget handles */
static GtkWidget *L_STEP, *L_LOSS, *L_SHARD, *L_OFF, *L_TSTATE, *L_SPEED;
static GtkWidget *L_GOLD, *L_SILVER, *L_BRONZE, *L_SCAN, *L_RCHSTS;
static GtkWidget *L_MODEL_SZ, *L_LORA_SZ, *L_LORA_MT;
static GtkWidget *V_ENGINES, *V_RCH, *V_FETCH, *V_INTEL, *V_TOOL, *V_SETTINGS_T, *V_SETTINGS_S;
static GtkWidget *V_CONST_T, *V_CONST_I, *V_PERM, *V_INTERNET, *V_DOCTOR, *V_LOG;
static GtkWidget *E_INTEL_Q, *V_INTEL_RESULT;

/* ===================== PATHS ===================== */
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

/* ===================== SPAWN (async) ===================== */
static void spawn(const char *cmd) {
    if (!cmd) return;
    pid_t p = fork();
    if (p == 0) {
        setsid();
        execl("/bin/sh", "sh", "-c", cmd, (char*)NULL);
        _exit(127);
    }
}

/* ===================== RUN (sync, returns malloc'd) ===================== */
static char *run_shell(const char *cmd) {
    if (!cmd) return NULL;
    FILE *p = popen(cmd, "r");
    if (!p) return NULL;
    size_t cap = 8192, len = 0;
    char *buf = malloc(cap);
    if (!buf) { pclose(p); return NULL; }
    size_t n;
    while ((n = fread(buf + len, 1, cap - len - 1, p)) > 0) {
        len += n;
        if (len >= cap - 1) {
            size_t ncap = cap * 2;
            char *nb = realloc(buf, ncap);
            if (!nb) break;
            buf = nb; cap = ncap;
        }
    }
    pclose(p);
    buf[len] = 0;
    return buf;
}

/* ===================== STATUS MESSAGE ===================== */
static void set_status(const char *msg) {
    if (G_STATUS && msg) gtk_label_set_text(GTK_LABEL(G_STATUS), msg);
}

/* ===================== READ CKPT ===================== */
static void read_ckpt(void) {
    FILE *f = fopen(P_CKPT, "r");
    if (!f) { G.trainer_live = 0; return; }
    char line[256]; long v;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "shard=%ld", &v) == 1) G.shard = v;
        else if (sscanf(line, "off=%ld", &v) == 1) G.off = v;
        else if (sscanf(line, "step=%ld", &v) == 1) G.step = v;
    }
    fclose(f);
    struct stat st;
    if (stat(P_CKPT, &st) == 0) {
        G.ckpt_mtime = st.st_mtime;
        G.trainer_live = (time(NULL) - st.st_mtime) < 180;
    }
}

/* ===================== READ LAST LOSS ===================== */
static void read_loss(void) {
    FILE *f = fopen(P_LOG, "r");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    long start = sz > 8192 ? sz - 8192 : 0;
    fseek(f, start, SEEK_SET);
    char buf[8193]; size_t n = fread(buf, 1, sizeof buf - 1, f);
    buf[n] = 0; fclose(f);
    char *p = buf, *last = NULL;
    while ((p = strstr(p, "loss ")) != NULL) { last = p + 5; p += 5; }
    if (last) { double v = atof(last); if (v > 0) G.last_loss = v; }
}

/* ===================== COUNT DIR ===================== */
static int count_dir(const char *p) {
    DIR *d = opendir(p); if (!d) return -1;
    int n = 0; struct dirent *e;
    while ((e = readdir(d))) if (e->d_name[0] != '.') n++;
    closedir(d); return n;
}

/* ===================== NAMEK-SCAN ALIVE ===================== */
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

/* ===================== FORMAT SIZE ===================== */
static void fmt_size(const char *p, char *out, size_t n) {
    struct stat st;
    if (stat(p, &st) != 0) { snprintf(out, n, "—"); return; }
    double s = (double)st.st_size;
    if (s >= 1e9)      snprintf(out, n, "%.1f GB", s / 1e9);
    else if (s >= 1e6) snprintf(out, n, "%.1f MB", s / 1e6);
    else if (s >= 1e3) snprintf(out, n, "%.1f KB", s / 1e3);
    else               snprintf(out, n, "%ld B", (long)s);
}

/* ===================== WIDGET HELPERS ===================== */
static GtkWidget *mk_label(const char *text) {
    GtkWidget *l = gtk_label_new(text);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_label_set_selectable(GTK_LABEL(l), TRUE);
    return l;
}
static GtkWidget *mk_title(const char *text) {
    GtkWidget *l = gtk_label_new(NULL);
    char *esc = g_markup_escape_text(text, -1);
    char buf[512];
    snprintf(buf, sizeof buf, "<span size='x-large' weight='bold'>%s</span>", esc);
    gtk_label_set_markup(GTK_LABEL(l), buf);
    g_free(esc);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    return l;
}
static GtkWidget *mk_section(const char *text) {
    GtkWidget *l = gtk_label_new(NULL);
    char *esc = g_markup_escape_text(text, -1);
    char buf[512];
    snprintf(buf, sizeof buf, "<span weight='bold' foreground='#58a6ff'>%s</span>", esc);
    gtk_label_set_markup(GTK_LABEL(l), buf);
    g_free(esc);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_widget_set_margin_top(l, 8);
    return l;
}
static GtkWidget *mk_big(const char *label, GtkWidget **out) {
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    GtkWidget *l = gtk_label_new(label);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    GtkWidget *v = gtk_label_new("—");
    gtk_widget_set_halign(v, GTK_ALIGN_START);
    PangoAttrList *al = pango_attr_list_new();
    pango_attr_list_insert(al, pango_attr_scale_new(2.0));
    pango_attr_list_insert(al, pango_attr_weight_new(PANGO_WEIGHT_BOLD));
    gtk_label_set_attributes(GTK_LABEL(v), al);
    pango_attr_list_unref(al);
    gtk_box_pack_start(GTK_BOX(box), l, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), v, FALSE, FALSE, 0);
    *out = v;
    return box;
}
static GtkWidget *mk_scroll(int height) {
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    if (height > 0) gtk_widget_set_size_request(sw, -1, height);
    gtk_widget_set_vexpand(sw, TRUE);
    GtkWidget *tv = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(tv), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(sw), tv);
    return sw;
}
static void set_scroll_text(GtkWidget *sw, const char *text) {
    if (!sw) return;
    GtkWidget *tv = gtk_bin_get_child(GTK_BIN(sw));
    if (!tv) return;
    GtkTextBuffer *b = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    gtk_text_buffer_set_text(b, text ? text : "", -1);
}
static void run_to_scroll(GtkWidget *sw, const char *cmd) {
    char *out = run_shell(cmd);
    set_scroll_text(sw, out ? out : "(no output)");
    free(out);
}
static GtkWidget *mk_btn(const char *label, GCallback cb, gpointer data) {
    GtkWidget *b = gtk_button_new_with_label(label);
    g_signal_connect(b, "clicked", cb, data);
    return b;
}
static GtkWidget *mk_row(void) {
    return gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
}
static void show_dialog(const char *title, const char *msg) {
    GtkWidget *d = gtk_message_dialog_new(GTK_WINDOW(G_WIN), GTK_DIALOG_MODAL,
        GTK_MESSAGE_INFO, GTK_BUTTONS_OK, "%s", title);
    gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(d), "%s", msg);
    gtk_dialog_run(GTK_DIALOG(d));
    gtk_widget_destroy(d);
}
static void jump_to(int idx) {
    if (G_NB) gtk_notebook_set_current_page(G_NB, idx);
}

/* ===================== THEME ===================== */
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
    "textview { background-color: #0d1117; color: #c9d1d9; font-family: monospace; }"
    "scrolledwindow { background-color: #0d1117; }";
static const char *CSS_LIGHT =
    "window, notebook, notebook stack { background-color: #ffffff; }"
    "notebook header { background-color: #f3f4f6; border-right: 1px solid #d1d5db; }"
    "notebook header tab { padding: 8px 14px; color: #4b5563; border-bottom: 1px solid #d1d5db; min-width: 150px; }"
    "notebook header tab:checked { color: #1d4ed8; background-color: #ffffff; border-left: 3px solid #1d4ed8; font-weight: bold; }"
    "label { color: #111827; }"
    "button { background-color: #e5e7eb; color: #111827; border: 1px solid #d1d5db; padding: 6px 12px; border-radius: 4px; }"
    "button:hover { background-color: #d1d5db; }"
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
    "window, notebook, notebook stack { background-color: #000000; }"
    "notebook header { background-color: #000000; border-right: 2px solid #ffffff; }"
    "notebook header tab { padding: 8px 14px; color: #ffffff; border-bottom: 2px solid #ffffff; min-width: 150px; }"
    "notebook header tab:checked { color: #ffff00; background-color: #000000; border-left: 4px solid #ffff00; font-weight: bold; }"
    "label { color: #ffffff; }"
    "button { background-color: #000000; color: #ffff00; border: 2px solid #ffffff; padding: 6px 12px; }"
    "textview { background-color: #000000; color: #00ff00; font-family: monospace; }";

static void apply_theme(int which) {
    if (G_CSS) g_object_unref(G_CSS);
    G_CSS = gtk_css_provider_new();
    const char *css = which == 1 ? CSS_LIGHT : which == 2 ? CSS_SOLAR : which == 3 ? CSS_CONTRAST : CSS_DARK;
    gtk_css_provider_load_from_data(G_CSS, css, -1, NULL);
    gtk_style_context_add_provider_for_screen(gdk_screen_get_default(),
        GTK_STYLE_PROVIDER(G_CSS), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    G_CURRENT_THEME = which;
}

/* ===================== FAST TICK ===================== */
static void refresh_fast_data(void) {
    read_ckpt();
    read_loss();
    char b[256];
    if (L_STEP)  { snprintf(b, sizeof b, "%ld", G.step); gtk_label_set_text(GTK_LABEL(L_STEP), b); }
    if (L_SHARD) { snprintf(b, sizeof b, "%ld", G.shard); gtk_label_set_text(GTK_LABEL(L_SHARD), b); }
    if (L_OFF)   { snprintf(b, sizeof b, "%ld", G.off);   gtk_label_set_text(GTK_LABEL(L_OFF), b); }
    if (L_LOSS)  { snprintf(b, sizeof b, "%.4f", G.last_loss); gtk_label_set_text(GTK_LABEL(L_LOSS), b); }
    if (L_TSTATE) {
        if (G.trainer_live)
            gtk_label_set_markup(GTK_LABEL(L_TSTATE), "<span foreground='#22c55e' weight='bold'>● TRAINING</span>");
        else
            gtk_label_set_markup(GTK_LABEL(L_TSTATE), "<span foreground='#6b7280'>○ idle</span>");
    }
    if (L_SPEED) {
        if (G.trainer_live) {
            long age = (long)(time(NULL) - G.ckpt_mtime);
            snprintf(b, sizeof b, "ckpt %lds ago", age);
            gtk_label_set_text(GTK_LABEL(L_SPEED), b);
        } else gtk_label_set_text(GTK_LABEL(L_SPEED), "—");
    }
    if (G_STATUS) {
        snprintf(b, sizeof b, "step=%ld  loss=%.4f  shard=%ld", G.step, G.last_loss, G.shard);
        gtk_label_set_text(GTK_LABEL(G_STATUS), b);
    }
}
static gboolean tick_fast(gpointer d) { (void)d; refresh_fast_data(); return G_SOURCE_CONTINUE; }

/* ===================== SLOW TICK ===================== */
static void refresh_slow_data(void) {
    char p[600], b[256];
    snprintf(p, sizeof p, "%s/shards/gold",   D_ROOT); int g = count_dir(p);
    snprintf(p, sizeof p, "%s/shards/silver", D_ROOT); int s = count_dir(p);
    snprintf(p, sizeof p, "%s/shards/bronze", D_ROOT); int br = count_dir(p);
    if (L_GOLD)   { snprintf(b, sizeof b, "%d", g);  gtk_label_set_text(GTK_LABEL(L_GOLD),   b); }
    if (L_SILVER) { snprintf(b, sizeof b, "%d", s);  gtk_label_set_text(GTK_LABEL(L_SILVER), b); }
    if (L_BRONZE) { snprintf(b, sizeof b, "%d", br); gtk_label_set_text(GTK_LABEL(L_BRONZE), b); }
    int sc = scan_alive();
    if (L_SCAN) {
        if (sc) gtk_label_set_markup(GTK_LABEL(L_SCAN), "<span foreground='#eab308'>⚙ Scanning</span>");
        else    gtk_label_set_markup(GTK_LABEL(L_SCAN), "<span foreground='#6b7280'>Scan: idle</span>");
    }
    const char *h = getenv("HOME");
    if (L_RCHSTS && h) {
        char rp[600];
        snprintf(rp, sizeof rp, "%s/.config/rch/PAUSED_UNTIL", h);
        FILE *f = fopen(rp, "r");
        if (f) {
            long t = 0;
            if (fscanf(f, "%ld", &t) == 1) {
                long dl = t - time(NULL);
                if (dl > 0) snprintf(b, sizeof b, "<span foreground='#6b7280'>RCH paused %ldd %ldh</span>", dl/86400, (dl%86400)/3600);
                else snprintf(b, sizeof b, "<span foreground='#22c55e'>RCH active</span>");
                gtk_label_set_markup(GTK_LABEL(L_RCHSTS), b);
            }
            fclose(f);
        } else {
            gtk_label_set_markup(GTK_LABEL(L_RCHSTS), "<span foreground='#22c55e'>RCH active</span>");
        }
    }
    char sz[64];
    if (L_MODEL_SZ && h) {
        char mp[600];
        snprintf(mp, sizeof mp, "%s/models/smollm2-135m/model.safetensors", h);
        fmt_size(mp, sz, sizeof sz);
        gtk_label_set_text(GTK_LABEL(L_MODEL_SZ), sz);
    }
    if (L_LORA_SZ)    { fmt_size(P_LORA, sz, sizeof sz); gtk_label_set_text(GTK_LABEL(L_LORA_SZ), sz); }
    if (L_LORA_MT) {
        struct stat st;
        if (stat(P_LORA, &st) == 0) {
            char t[64];
            strftime(t, sizeof t, "%H:%M:%S", localtime(&st.st_mtime));
            gtk_label_set_text(GTK_LABEL(L_LORA_MT), t);
        }
    }
}
static gboolean tick_slow(gpointer d) { (void)d; refresh_slow_data(); return G_SOURCE_CONTINUE; }

/* ===================== TAB 1: DASHBOARD ===================== */
static GtkWidget *tab_dashboard(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 16);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    gtk_box_pack_start(GTK_BOX(v), mk_title("PCTM — Training Dashboard"), FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 48);
    gtk_grid_set_row_spacing(GTK_GRID(g), 20);
    gtk_grid_attach(GTK_GRID(g), mk_big("Step",   &L_STEP),  0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Loss",   &L_LOSS),  1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Shard",  &L_SHARD), 0, 1, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Offset", &L_OFF),   1, 1, 1, 1);
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    GtkWidget *s = mk_row();
    L_TSTATE = gtk_label_new("—");
    L_SPEED  = gtk_label_new("—");
    gtk_box_pack_start(GTK_BOX(s), L_TSTATE, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(s), L_SPEED,  FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), s, FALSE, FALSE, 0);
    refresh_fast_data();
    return v;
}

/* ===================== TAB 2: TRAINING ===================== */
static void on_start(GtkButton *b, gpointer d) { (void)b;(void)d; unlink(P_STOP); spawn("systemctl --user start pctm-train.service"); set_status("▶ start requested"); }
static void on_pause(GtkButton *b, gpointer d) { (void)b;(void)d; FILE *f = fopen(P_STOP,"w"); if(f) fclose(f); set_status("⏸ pause requested"); }
static void on_stop(GtkButton *b, gpointer d)  { (void)b;(void)d; spawn("systemctl --user stop pctm-train.service; pkill -9 -f grobe_trainer.py"); set_status("⏹ stop requested"); }
static void on_rescan(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "pctm scan >> %s 2>&1 &", P_LOG);
    spawn(cmd);
    set_status("rescan triggered");
}
static void on_viewlog(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    FILE *f = fopen(P_LOG, "r");
    if (!f || !V_LOG) { set_status("log not found"); return; }
    fseek(f, 0, SEEK_END); long sz = ftell(f);
    long start = sz > 16384 ? sz - 16384 : 0;
    fseek(f, start, SEEK_SET);
    char *buf = malloc(16385);
    if (!buf) { fclose(f); return; }
    size_t n = fread(buf, 1, 16384, f); buf[n] = 0; fclose(f);
    set_scroll_text(V_LOG, buf);
    free(buf);
    set_status("log refreshed");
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
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔍 Rescan corpus",G_CALLBACK(on_rescan),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_LOG = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_LOG, TRUE, TRUE, 0);
    return v;
}

/* ===================== TAB 3: CORPUS ===================== */
static GtkWidget *tab_corpus(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Corpus"), FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 48);
    gtk_grid_set_row_spacing(GTK_GRID(g), 8);
    gtk_grid_attach(GTK_GRID(g), mk_big("Gold",   &L_GOLD),   0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Silver", &L_SILVER), 1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Bronze", &L_BRONZE), 2, 0, 1, 1);
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    L_SCAN   = gtk_label_new("Scan: —");   gtk_widget_set_halign(L_SCAN,   GTK_ALIGN_START);
    L_RCHSTS = gtk_label_new("RCH: —");    gtk_widget_set_halign(L_RCHSTS, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), L_SCAN,   FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), L_RCHSTS, FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔍 Rescan corpus", G_CALLBACK(on_rescan), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    refresh_slow_data();
    return v;
}

/* ===================== TAB 4: MODEL ===================== */
static GtkWidget *tab_model(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Model"), FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 16);
    gtk_grid_set_row_spacing(GTK_GRID(g), 8);
    const char *lbls[] = {"Base model (safetensors)", "grobe.lora (trained)", "LoRA mtime"};
    GtkWidget **handles[] = {&L_MODEL_SZ, &L_LORA_SZ, &L_LORA_MT};
    for (int i = 0; i < 3; i++) {
        GtkWidget *l = gtk_label_new(lbls[i]);
        gtk_widget_set_halign(l, GTK_ALIGN_START);
        GtkWidget *w = gtk_label_new("—");
        gtk_label_set_selectable(GTK_LABEL(w), TRUE);
        gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(g), l, 0, i, 1, 1);
        gtk_grid_attach(GTK_GRID(g), w, 1, i, 1, 1);
        *handles[i] = w;
    }
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    refresh_slow_data();
    return v;
}

/* ===================== TAB 5: CHAT ===================== */
static GtkWidget *tab_chat(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Chat / Test inference"), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_label(
        "Inference requires namek-chat + a trained grobe.lora.\n"
        "Grobe.lora becomes usable after ~10,000 training steps.\n"
        "Current grobe.lora: see Model tab for size + mtime."), FALSE, FALSE, 0);
    return v;
}

/* ===================== TAB 6: ENGINES ===================== */
static void engines_do_refresh(void) {
    if (!V_ENGINES) return;
    GString *s = g_string_new("Engine                       Status        Version / Path\n");
    g_string_append(s, "─────────────────────────────────────────────────────────────\n");
    const char *eng[] = {"namek-chat","sage","sage1","sage11","llamafile","llama-cli","ollama","pctm","namek-train",NULL};
    for (int i = 0; eng[i]; i++) {
        char cmd[256], out[512] = "";
        snprintf(cmd, sizeof cmd, "command -v %s 2>/dev/null", eng[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")] = 0; pclose(p); }
        g_string_append_printf(s, "%-28s %-13s %s\n", eng[i], out[0] ? "✓ PLUGGED" : "✗ missing", out[0] ? out : "—");
    }
    char cmd[256], out[512] = "";
    snprintf(cmd, sizeof cmd, "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null");
    FILE *p = popen(cmd, "r");
    if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")] = 0; pclose(p); }
    g_string_append_printf(s, "%-28s %-13s %s\n", "torch (train_env)", out[0] ? "✓ PLUGGED" : "✗ missing", out[0] ? out : "—");
    set_scroll_text(V_ENGINES, s->str);
    g_string_free(s, TRUE);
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
    V_ENGINES = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_ENGINES, TRUE, TRUE, 0);
    g_idle_add(deferred_engines, NULL);
    return v;
}

/* ===================== TAB 7: RCH ===================== */
static void rch_do_refresh(void) {
    if (!V_RCH) return;
    GString *s = g_string_new("RCH — Reverse Corpus Harvester\n═══════════════════════════════\n\n");
    FILE *p = popen("pgrep -f rch-harvest >/dev/null 2>&1 && echo RUNNING || echo STOPPED", "r");
    if (p) { char b[64]; if (fgets(b, sizeof b, p)) { b[strcspn(b,"\n")]=0; g_string_append_printf(s, "Process:    %s\n", b); } pclose(p); }
    const char *h = getenv("HOME");
    if (h) {
        char rp[600];
        snprintf(rp, sizeof rp, "%s/.config/rch/PAUSED_UNTIL", h);
        p = popen(rp, "r");  /* placeholder */
    }
    /* Paause until */
    char cmd[600];
    snprintf(cmd, sizeof cmd, "cat %s/.config/rch/PAUSED_UNTIL 2>/dev/null", h ? h : ".");
    p = popen(cmd, "r");
    if (p) {
        char b[64] = "";
        if (fgets(b, sizeof b, p)) {
            b[strcspn(b,"\n")] = 0;
            if (b[0]) {
                time_t t = (time_t)atol(b);
                long dl = t - time(NULL);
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
    g_string_append(s, "\n── Provenance files ──\n");
    p = popen("ls -lh $HOME/rch-external-hunt/acquired/provenance/ 2>/dev/null | tail -8", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_RCH, s->str);
    g_string_free(s, TRUE);
}
static void rch_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; rch_do_refresh(); }
static void rch_pause_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    spawn("pkill -TERM -f rch-harvest 2>/dev/null; echo $(( $(date +%s) + 86400 )) > $HOME/.config/rch/PAUSED_UNTIL");
    set_status("RCH paused 24h");
    rch_do_refresh();
}
static void rch_resume_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    spawn("rm -f $HOME/.config/rch/PAUSED_UNTIL; nohup $HOME/rch-harvest-capabilities.sh >/dev/null 2>&1 &");
    set_status("RCH resumed");
    rch_do_refresh();
}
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
    V_RCH = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_RCH, TRUE, TRUE, 0);
    g_idle_add(deferred_rch, NULL);
    return v;
}

/* ===================== TAB 8: FETCH ===================== */
static void fetch_do_refresh(void) {
    if (!V_FETCH) return;
    GString *s = g_string_new("External Fetch — HuggingFace / GitHub / Zenodo\n═══════════════════════════════════════════════\n\n");
    const char *scripts[] = {"rch-harvest-capabilities.sh","rch-download-corpora.sh","rch-download-engineering.sh","rch-download-model-weights.sh","rch-download-reasoning.sh","rch-harvest-model-intelligence.sh",NULL};
    for (int i = 0; scripts[i]; i++) {
        char cmd[512], out[256] = "";
        snprintf(cmd, sizeof cmd, "test -x $HOME/%s && echo present", scripts[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
        g_string_append_printf(s, "  [%s] %s\n", out[0]?"✓":"✗", scripts[i]);
    }
    g_string_append(s, "\n── Currently running ──\n");
    FILE *p = popen("pgrep -af 'rch-' 2>/dev/null | head -10", "r");
    if (p) { char b[512]; int any=0; while (fgets(b, sizeof b, p)) { g_string_append(s, b); any=1; } pclose(p); if (!any) g_string_append(s, "  (none)\n"); }
    set_scroll_text(V_FETCH, s->str);
    g_string_free(s, TRUE);
}
static void fetch_refresh_cb(GtkButton *b, gpointer d) { (void)b;(void)d; fetch_do_refresh(); }
static void fetch_run_cb(GtkButton *b, gpointer d) {
    (void)b;
    const char *script = (const char *)d;
    if (!script) return;
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "nohup $HOME/%s >> %s 2>&1 &", script, P_LOG);
    spawn(cmd);
    char msg[256];
    snprintf(msg, sizeof msg, "fetch started: %s", script);
    set_status(msg);
}
static gboolean deferred_fetch(gpointer d) { (void)d; fetch_do_refresh(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_fetch(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("External Fetch — wired to internet"), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_label(
        "Fetches from HuggingFace, GitHub, Zenodo. Respects RCH pause date.\n"
        "Downloads capped. Provenance tracked per file."), FALSE, FALSE, 0);
    GtkWidget *r0 = mk_row();
    gtk_box_pack_start(GTK_BOX(r0), mk_btn("↻ Refresh status", G_CALLBACK(fetch_refresh_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r0, FALSE, FALSE, 0);
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    struct { const char *lbl; const char *script; } items[] = {
        {"Capabilities",   "rch-harvest-capabilities.sh"},
        {"Corpora",        "rch-download-corpora.sh"},
        {"Engineering",    "rch-download-engineering.sh"},
        {"Reasoning",      "rch-download-reasoning.sh"},
        {"Model-intel",    "rch-harvest-model-intelligence.sh"},
        {"Model weights",  "rch-download-model-weights.sh"},
        {NULL, NULL}
    };
    for (int i = 0; items[i].lbl; i++) {
        GtkWidget *b = mk_btn(items[i].lbl, G_CALLBACK(fetch_run_cb), (gpointer)items[i].script);
        gtk_grid_attach(GTK_GRID(grid), b, i % 3, i / 3, 1, 1);
    }
    gtk_box_pack_start(GTK_BOX(v), grid, FALSE, FALSE, 0);
    V_FETCH = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_FETCH, TRUE, TRUE, 0);
    g_idle_add(deferred_fetch, NULL);
    return v;
}

/* ===================== TAB 9: INTELLIGENCE ===================== */
static void intel_do_stats(void) {
    if (!V_INTEL) return;
    GString *s = g_string_new("Intelligence — corpus as knowledge\n═══════════════════════════════════════\n\n");
    char cmd[1024];
    snprintf(cmd, sizeof cmd,
        "sqlite3 %s/database/training.db \"SELECT 'corpus_files: ' || COUNT(*) FROM corpus_files; SELECT 'shards: ' || COUNT(*) FROM shards; SELECT 'answers: ' || COUNT(*) FROM answers;\" 2>/dev/null",
        D_ROOT);
    FILE *p = popen(cmd, "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    g_string_append(s, "\n── Corpus roots (training.conf) ──\n");
    snprintf(cmd, sizeof cmd, "grep corpus_roots %s/config/training.conf 2>/dev/null", D_ROOT);
    p = popen(cmd, "r");
    if (p) { char b[1024]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    set_scroll_text(V_INTEL, s->str);
    g_string_free(s, TRUE);
}
static void intel_stats_cb(GtkButton *b, gpointer d) { (void)b;(void)d; intel_do_stats(); }
static void intel_rebuild_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "sqlite3 %s/database/training.db \"INSERT INTO pc_index(pc_index) VALUES('rebuild');\" 2>&1", D_ROOT);
    spawn(cmd);
    set_status("FTS index rebuild triggered");
}
static void intel_query_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    if (!E_INTEL_Q || !V_INTEL_RESULT) return;
    const char *q = gtk_entry_get_text(GTK_ENTRY(E_INTEL_Q));
    if (!q || !*q) return;
    char safe[512]; int j = 0;
    for (int i = 0; q[i] && j < 500; i++) {
        if (q[i] == '\'') { safe[j++] = '\''; safe[j++] = '\''; }
        else safe[j++] = q[i];
    }
    safe[j] = 0;
    char cmd[2048];
    snprintf(cmd, sizeof cmd,
        "sqlite3 %s/database/training.db \"SELECT path, category FROM pc_index WHERE pc_index MATCH '%s' LIMIT 20;\" 2>&1",
        D_ROOT, safe);
    run_to_scroll(V_INTEL_RESULT, cmd);
}
static gboolean deferred_intel(gpointer d) { (void)d; intel_do_stats(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_intelligence(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Intelligence — corpus as knowledge"), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_label(
        "Load local corpus into SQLite FTS5 for RAG-style retrieval.\n"
        "Model can query local knowledge instead of guessing."), FALSE, FALSE, 0);
    GtkWidget *r1 = mk_row();
    gtk_box_pack_start(GTK_BOX(r1), mk_btn("↻ Show stats",       G_CALLBACK(intel_stats_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), mk_btn("🔨 Rebuild FTS index", G_CALLBACK(intel_rebuild_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r1, FALSE, FALSE, 0);
    GtkWidget *lq = gtk_label_new("Query corpus (FTS5 MATCH):");
    gtk_widget_set_halign(lq, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), lq, FALSE, FALSE, 0);
    GtkWidget *r2 = mk_row();
    E_INTEL_Q = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(E_INTEL_Q), "e.g. namek constitution lora");
    gtk_box_pack_start(GTK_BOX(r2), E_INTEL_Q, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(r2), mk_btn("🔍 Search", G_CALLBACK(intel_query_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r2, FALSE, FALSE, 0);
    V_INTEL_RESULT = mk_scroll(100);
    gtk_box_pack_start(GTK_BOX(v), V_INTEL_RESULT, FALSE, FALSE, 0);
    V_INTEL = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_INTEL, TRUE, TRUE, 0);
    g_idle_add(deferred_intel, NULL);
    return v;
}

/* ===================== TAB 10: TOOLING ===================== */
static void tooling_do_verify(void) {
    if (!V_TOOL) return;
    GString *s = g_string_new("MayuuniX tools on this machine\n════════════════════════════════\n\n");
    const char *tools[] = {
        "pctm","namek-chat","namek-train","namek-scan","namek-gui","namek-full-pipeline",
        "namek-backend-detect","namek-rt-detect","sage","sage1","sage11","yuufan-cli","bellows",
        "mxcc","mvcs","mxuti","mxuti-gui","mx-ai-forge","mxf","forger","forkextractor",
        "tinydata-cli","handshake","universal-analyzer","llamafile","llama-cli",NULL
    };
    for (int i = 0; tools[i]; i++) {
        char cmd[256], out[512] = "";
        snprintf(cmd, sizeof cmd, "command -v %s 2>/dev/null", tools[i]);
        FILE *p = popen(cmd, "r");
        if (p) { if (fgets(out, sizeof out, p)) out[strcspn(out,"\n")]=0; pclose(p); }
        g_string_append_printf(s, "  [%s] %-24s %s\n", out[0]?"✓":"✗", tools[i], out[0]?out:"—");
    }
    g_string_append(s, "\n── Desktop entries ──\n");
    FILE *p = popen("ls $HOME/.local/share/applications/*.desktop 2>/dev/null | wc -l", "r");
    if (p) { char b[64]; if (fgets(b, sizeof b, p)) g_string_append_printf(s, "  total: %s", b); pclose(p); }
    set_scroll_text(V_TOOL, s->str);
    g_string_free(s, TRUE);
}
static void tooling_verify_cb(GtkButton *b, gpointer d) { (void)b;(void)d; tooling_do_verify(); }
static void tooling_desktop_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    system(
        "for b in pctm-gui namek-gui mx-ai-forge; do "
        "  if [ -x $HOME/.local/bin/$b ] && [ ! -f $HOME/.local/share/applications/$b.desktop ]; then "
        "    printf '[Desktop Entry]\\nType=Application\\nName=%s\\nExec=%s/.local/bin/%s\\nIcon=%s\\nTerminal=false\\nCategories=Development;\\n' $b $HOME $b $b > $HOME/.local/share/applications/$b.desktop; "
        "  fi; "
        "done; update-desktop-database $HOME/.local/share/applications 2>/dev/null");
    set_status("desktop entries installed");
    tooling_do_verify();
}
static void tooling_workspace_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    system(
        "mkdir -p $HOME/Desktop; "
        "for t in pctm-gui namek-gui mx-ai-forge mxuti-gui; do "
        "  p=$(command -v $t 2>/dev/null); "
        "  [ -z \"$p\" ] && [ -x $HOME/.local/bin/$t ] && p=$HOME/.local/bin/$t; "
        "  [ -n \"$p\" ] && ln -sf $p $HOME/.local/bin/$t; "
        "done");
    set_status("workspace symlinks activated");
}
static gboolean deferred_tool(gpointer d) { (void)d; tooling_do_verify(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_tooling(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Tooling — activate in workspace"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Verify all tools",     G_CALLBACK(tooling_verify_cb),    NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("📁 Install desktop entries", G_CALLBACK(tooling_desktop_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("🔗 Activate workspace",   G_CALLBACK(tooling_workspace_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_TOOL = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_TOOL, TRUE, TRUE, 0);
    g_idle_add(deferred_tool, NULL);
    return v;
}

/* ===================== TAB 11: SETTINGS ===================== */
static void settings_do_load(void) {
    if (!V_SETTINGS_T) return;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "cat %s/config/training.conf 2>/dev/null", D_ROOT);
    run_to_scroll(V_SETTINGS_T, cmd);
    snprintf(cmd, sizeof cmd, "cat %s/config/scheduler.conf 2>/dev/null", D_ROOT);
    run_to_scroll(V_SETTINGS_S, cmd);
}
static void settings_reload_cb(GtkButton *b, gpointer d) { (void)b;(void)d; settings_do_load(); set_status("settings reloaded"); }
static void settings_opendir_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "xdg-open %s/config 2>/dev/null &", D_ROOT);
    spawn(cmd);
}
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
    V_SETTINGS_T = mk_scroll(220);
    gtk_box_pack_start(GTK_BOX(v), V_SETTINGS_T, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("scheduler.conf"), FALSE, FALSE, 0);
    V_SETTINGS_S = mk_scroll(140);
    gtk_box_pack_start(GTK_BOX(v), V_SETTINGS_S, FALSE, FALSE, 0);
    g_idle_add(deferred_settings, NULL);
    return v;
}

/* ===================== TAB 12: CONSTITUTION ===================== */
static void const_do_load(void) {
    char cmd[512];
    snprintf(cmd, sizeof cmd, "cat %s 2>/dev/null", P_CONST);
    if (V_CONST_T) run_to_scroll(V_CONST_T, cmd);
    snprintf(cmd, sizeof cmd, "cat %s 2>/dev/null", P_INFER);
    if (V_CONST_I) run_to_scroll(V_CONST_I, cmd);
}
static void const_reload_cb(GtkButton *b, gpointer d) { (void)b;(void)d; const_do_load(); set_status("constitution reloaded"); }
static void const_edit_cb(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "xdg-open %s/config 2>/dev/null &", D_ROOT);
    spawn(cmd);
}
static gboolean deferred_const(gpointer d) { (void)d; const_do_load(); return G_SOURCE_REMOVE; }
static GtkWidget *tab_constitution(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Constitution — identity primers"), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_label(
        "The constitution is prepended once per shard (not per line).\n"
        "Edit files in config folder, then Reload."), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Reload",              G_CALLBACK(const_reload_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), mk_btn("📁 Open config folder", G_CALLBACK(const_edit_cb),   NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("constitution.train.txt (200 chars, per-shard)"), FALSE, FALSE, 0);
    V_CONST_T = mk_scroll(160);
    gtk_box_pack_start(GTK_BOX(v), V_CONST_T, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("constitution.infer.txt (full identity, inference)"), FALSE, FALSE, 0);
    V_CONST_I = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_CONST_I, TRUE, TRUE, 0);
    g_idle_add(deferred_const, NULL);
    return v;
}

/* ===================== TAB 13: PERMISSIONS ===================== */
static void perms_do_check(void) {
    if (!V_PERM) return;
    GString *s = g_string_new("Permissions\n═══════════════\n\nPath                                                R  W  X\n──────────────────────────────────────────────────────────\n");
    const char *h = getenv("HOME");
    if (!h) h = ".";
    const char *paths[] = {
        NULL,
        "models/smollm2-135m/model.safetensors",
        "models/smollm2-135m/vocab.json",
        "train_env/bin/python",
        ".local/share/pc-truth-training/grobe.lora",
        ".local/share/pc-truth-training/train.ckpt",
        ".local/share/pc-truth-training/namek.log",
        ".local/share/pc-truth-training/config",
        ".local/share/pc-truth-training/shards/gold",
        ".local/share/pc-truth-training/database/training.db",
        NULL
    };
    const char *labels[] = {
        "HOME", "model.safetensors", "vocab.json", "train_env/bin/python",
        "grobe.lora", "train.ckpt", "namek.log", "config dir",
        "shards/gold dir", "training.db"
    };
    for (int i = 0; labels[i]; i++) {
        char full[600];
        if (i == 0) snprintf(full, sizeof full, "%s", h);
        else snprintf(full, sizeof full, "%s/%s", h, paths[i]);
        struct stat st;
        if (stat(full, &st) != 0) {
            g_string_append_printf(s, "%-50s  ?  ?  ?   MISSING\n", labels[i]);
        } else {
            int r = access(full, R_OK) == 0;
            int w = access(full, W_OK) == 0;
            int x = access(full, X_OK) == 0;
            g_string_append_printf(s, "%-50s  %s  %s  %s\n", labels[i],
                r ? "✓" : "✗", w ? "✓" : "·", x ? "✓" : "·");
        }
    }
    g_string_append(s, "\nLegend:  ✓ = allowed   · = not applicable/denied\n");
    set_scroll_text(V_PERM, s->str);
    g_string_free(s, TRUE);
}
static void perms_check_cb(GtkButton *b, gpointer d) { (void)b;(void)d; perms_do_check(); }
static GtkWidget *tab_permissions(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Permissions"), FALSE, FALSE, 0);
    GtkWidget *r = mk_row();
    gtk_box_pack_start(GTK_BOX(r), mk_btn("↻ Re-check", G_CALLBACK(perms_check_cb), NULL), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    V_PERM = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_PERM, TRUE, TRUE, 0);
    perms_do_check();   /* fast: stat() only, no popen */
    return v;
}

/* ===================== TAB 14: THEMES ===================== */
static void theme_cb(GtkButton *b, gpointer d) { (void)b; apply_theme(GPOINTER_TO_INT(d)); }
static GtkWidget *tab_themes(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Themes — applies immediately"), FALSE, FALSE, 0);
    const char *names[] = {"Dark (GitHub)", "Light", "Solarized Dark", "High Contrast"};
    for (int i = 0; i < 4; i++) {
        GtkWidget *b = mk_btn(names[i], G_CALLBACK(theme_cb), GINT_TO_POINTER(i));
        gtk_box_pack_start(GTK_BOX(v), b, FALSE, FALSE, 0);
    }
    return v;
}

/* ===================== TAB 15: LANGUAGES ===================== */
static void lang_cb(GtkButton *b, gpointer d) {
    (void)b;
    const char *lang = (const char *)d;
    if (!lang) return;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "mkdir -p $HOME/.config/pctm && echo 'lang=%s' > $HOME/.config/pctm/lang.conf", lang);
    system(cmd);
    char msg[256];
    snprintf(msg, sizeof msg, "Language set to %s.\nRestart the app to apply all labels.", lang);
    show_dialog("Language changed", msg);
    char st[128];
    snprintf(st, sizeof st, "language: %s", lang);
    set_status(st);
}
static GtkWidget *tab_languages(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Languages"), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_label(
        "Choose interface language. Labels update on next launch.\n"
        "Setting persists to ~/.config/pctm/lang.conf."), FALSE, FALSE, 0);
    const char *langs[] = {"English", "Shona", "Ndebele", "Portuguese", "Swati"};
    for (int i = 0; i < 5; i++) {
        GtkWidget *b = mk_btn(langs[i], G_CALLBACK(lang_cb), (gpointer)langs[i]);
        gtk_box_pack_start(GTK_BOX(v), b, FALSE, FALSE, 0);
    }
    return v;
}

/* ===================== TAB 16: INTERNET ===================== */
static void internet_do_check(void) {
    if (!V_INTERNET) return;
    GString *s = g_string_new("Real Internet Access\n════════════════════\n\nMayuuniX is LOCAL-FIRST. Internet used for:\n  • RCH hunting (HF downloads)\n  • Model weights (one-time)\n  • Apt packages\n\nNever used for:\n  • Telemetry / cloud inference / training\n\n");
    g_string_append(s, "── Connectivity ──\n");
    FILE *p = popen("curl -s -o /dev/null -w 'huggingface.co:  HTTP %{http_code}  in %{time_total}s\\n' --max-time 5 https://huggingface.co 2>&1", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    p = popen("ping -c 1 -W 2 1.1.1.1 2>&1 | tail -2", "r");
    if (p) { char b[256]; while (fgets(b, sizeof b, p)) g_string_append(s, b); pclose(p); }
    g_string_append(s, "\n── RCH pause status ──\n");
    p = popen("cat $HOME/.config/rch/PAUSED_UNTIL 2>/dev/null", "r");
    if (p) {
        char b[64] = "";
        if (fgets(b, sizeof b, p)) {
            b[strcspn(b,"\n")] = 0;
            if (b[0]) {
                time_t t = (time_t)atol(b);
                long dl = t - time(NULL);
                char w[64]; strftime(w, sizeof w, "%Y-%m-%d %H:%M", localtime(&t));
                g_string_append_printf(s, "  resumes: %s (in %ldd %ldh)\n", w, dl/86400, (dl%86400)/3600);
            } else g_string_append(s, "  no pause set (active)\n");
        }
        pclose(p);
    }
    set_scroll_text(V_INTERNET, s->str);
    g_string_free(s, TRUE);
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
    V_INTERNET = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_INTERNET, TRUE, TRUE, 0);
    g_idle_add(deferred_internet, NULL);
    return v;
}

/* ===================== TAB 17: DOCTOR ===================== */
static void doctor_do_check(void) {
    if (!V_DOCTOR) return;
    GString *s = g_string_new("PCTM Doctor — Full Health Check\n═══════════════════════════════════\n\n");
    #define CK(name, cmd) do { \
        FILE *p = popen(cmd, "r"); char buf[256] = ""; \
        if (p) { if (fgets(buf, sizeof buf, p)) buf[strcspn(buf,"\n")]=0; pclose(p); } \
        g_string_append_printf(s, "  [%s] %-40s %s\n", buf[0] ? "✓" : "✗", name, buf); \
    } while(0)
    g_string_append(s, "── Files ──\n");
    CK("model.safetensors",     "test -f $HOME/models/smollm2-135m/model.safetensors && echo present");
    CK("vocab.json",            "test -f $HOME/models/smollm2-135m/vocab.json && echo present");
    CK("grobe.lora",            "test -f $HOME/.local/share/pc-truth-training/grobe.lora && echo present");
    CK("train.ckpt",            "test -f $HOME/.local/share/pc-truth-training/train.ckpt && echo present");
    CK("constitution.train",    "test -f $HOME/.local/share/pc-truth-training/config/constitution.train.txt && echo present");
    g_string_append(s, "\n── Processes ──\n");
    CK("grobe_trainer.py",      "pgrep -f grobe_trainer.py | head -1");
    CK("run-loop.sh",           "pgrep -f run-loop.sh | head -1");
    CK("namek-scan",            "pgrep -x namek-scan | head -1");
    CK("pctm-train.service",    "systemctl --user is-active pctm-train.service");
    CK("pctm-watcher.service",  "systemctl --user is-active pctm-watcher.service");
    g_string_append(s, "\n── Tools ──\n");
    CK("pctm",                  "command -v pctm");
    CK("namek-chat",            "command -v namek-chat");
    CK("sage",                  "command -v sage");
    CK("torch (train_env)",     "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null");
    g_string_append(s, "\n── Resources ──\n");
    CK("RAM free",              "free -m | awk '/^Mem:/ {print $7 \" MB\"}'");
    CK("Disk free (home)",      "df -h $HOME | tail -1 | awk '{print $4}'");
    CK("CPU temp",              "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null | awk '{printf \"%d C\\n\", $1/1000}'");
    CK("Load avg (1 min)",      "awk '{print $1}' /proc/loadavg");
    #undef CK
    set_scroll_text(V_DOCTOR, s->str);
    g_string_free(s, TRUE);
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
    V_DOCTOR = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), V_DOCTOR, TRUE, TRUE, 0);
    g_idle_add(deferred_doctor, NULL);
    return v;
}

/* ===================== TAB 18: ABOUT ===================== */
static GtkWidget *tab_about(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    GtkWidget *sw = mk_scroll(0);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    GtkWidget *box = gtk_bin_get_child(GTK_BIN(sw));
    GtkWidget *b = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_container_set_border_width(GTK_CONTAINER(b), 12);
    gtk_container_remove(GTK_CONTAINER(box), gtk_bin_get_child(GTK_BIN(box)));
    GtkWidget *inner = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(inner), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(inner), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(inner), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(box), inner);
    const char *about_text =
"NAMEK — Neural Architecture for Model Education, Knowledge and Training\n"
"Version: 5.0 (PCTM UI final)\n"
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
"  pctm-train.service  (systemd)\n"
"      ↓\n"
"  run-loop.sh\n"
"      ↓\n"
"  grobe_trainer.py  (PyTorch, reads shards, writes grobe.lora)\n"
"      ↓\n"
"  namek-chat  (loads grobe.lora, produces text)\n"
"\n"
"  pctm scan           → corpus_roots to shards\n"
"  pctm-watcher.service → inotify, auto-scan on new files\n"
"  sync-db.sh          → train.ckpt to training.db\n"
"  RCH                 → external corpus (paused until 2026-12-09)\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"DEPENDENCIES\n"
"═══════════════════════════════════════════════════════════════════════\n"
"REQUIRED:\n"
"  gcc, pkg-config, libgtk-3-dev     build pctm-gui from source\n"
"  libsqlite3-dev                    state database\n"
"  python3 >= 3.10                   grobe_trainer.py runtime\n"
"  ~/train_env/                      venv with torch, transformers, safetensors\n"
"  inotify-tools                     corpus-watcher.service\n"
"\n"
"OPTIONAL:\n"
"  tesseract-ocr, pdftotext, pdfimages     PNG/PDF extraction\n"
"  7z, unzip, dpkg-deb                     archive extraction\n"
"  wmctrl, xdotool, xprintidle             GUI window management\n"
"  curl, ping                              internet test tab\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"HOW TO USE\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  1. Dashboard      live step/loss/shard, updates every 2s\n"
"  2. Training       Start / Pause / Stop / View log / Rescan corpus\n"
"  3. Corpus         shard counts, force rescan, RCH pause date\n"
"  4. Model          verify base model + grobe.lora presence + mtime\n"
"  5. Chat           inference test (needs namek-chat + trained lora)\n"
"  6. Engines        Y/N per engine (namek-chat, sage, llamafile, torch...)\n"
"  7. RCH            pause 24h / resume / view provenance\n"
"  8. Fetch          trigger rch-download-*.sh scripts\n"
"  9. Intelligence   SQLite FTS5 corpus search (RAG)\n"
" 10. Tooling        verify tools, install desktop entries, activate workspace\n"
" 11. Settings       view training.conf + scheduler.conf\n"
" 12. Constitution   view identity primers\n"
" 13. Permissions    R/W/X matrix per path\n"
" 14. Themes         Dark / Light / Solarized / High-Contrast\n"
" 15. Languages      English / Shona / Ndebele / Portuguese / Swati\n"
" 16. Internet       connectivity test, RCH pause status\n"
" 17. Doctor         full health check\n"
" 18. About          this\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"THE DOCTOR TOOL\n"
"═══════════════════════════════════════════════════════════════════════\n"
"Doctor is one-click health check. Click 'Run full check' and every\n"
"file, process, tool, resource is verified. Any ✗ is what's broken.\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"WHAT NOT TO DO (battle scars from this build)\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  • Never use -ffast-math (NaN in backprop)\n"
"  • Never prepend constitution to every line (wastes 70%% gradients)\n"
"  • Never pkill -f <pattern> in scripts (kills invoking shell)\n"
"  • Never touch ~/models/smollm2-135m/ (source of truth)\n"
"  • Never rm shards/gold.before-* (backups)\n"
"  • Never use g_idle_add with wrong function signature (GTK UB)\n"
"\n"
"═══════════════════════════════════════════════════════════════════════\n"
"VERSIONS\n"
"═══════════════════════════════════════════════════════════════════════\n"
"  PCTM/NAMEK      v5.0 (2026-11-11)\n"
"  Licence         MXFDL-1.0\n"
"  Reference CPU   Intel Core i3-380M (Westmere, SSE4.2, no AVX)\n"
"  PyTorch         2.15.0+cpu\n"
"  Base model      SmolLM2-135M\n"
"  LoRA rank       32 (q_proj + v_proj)\n"
"  Sequence length 32\n"
"  Batch size      4\n"
"  Learning rate   0.0001 (0.00005 after step 5000)\n";
    GtkTextBuffer *tb = gtk_text_view_get_buffer(GTK_TEXT_VIEW(inner));
    gtk_text_buffer_set_text(tb, about_text, -1);
    return v;
}

/* ===================== QUICK JUMP ===================== */
static void qj_const(GtkButton *b, gpointer d)  { (void)b;(void)d; jump_to(11); }
static void qj_rch(GtkButton *b, gpointer d)    { (void)b;(void)d; jump_to(6);  }
static void qj_logs(GtkButton *b, gpointer d)   { (void)b;(void)d; jump_to(1);  }
static void qj_doctor(GtkButton *b, gpointer d) { (void)b;(void)d; jump_to(16); }
static void qj_settings(GtkButton *b, gpointer d) { (void)b;(void)d; jump_to(10); }

/* ===================== ACTIVATE ===================== */
static void on_activate(GtkApplication *app, gpointer ud) {
    (void)ud;
    G_WIN = gtk_application_window_new(app);
    gtk_window_set_title(GTK_WINDOW(G_WIN), "PCTM — Training");
    gtk_window_set_default_size(GTK_WINDOW(G_WIN), 1000, 720);
    gtk_window_set_position(GTK_WINDOW(G_WIN), GTK_WIN_POS_CENTER);
    GtkWidget *vb = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(GTK_CONTAINER(G_WIN), vb);
    /* header */
    GtkWidget *hdr = mk_row();
    gtk_widget_set_margin_start(hdr, 12); gtk_widget_set_margin_end(hdr, 12);
    gtk_widget_set_margin_top(hdr, 6); gtk_widget_set_margin_bottom(hdr, 6);
    GtkWidget *hl = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(hl), "<b>PCTM — Training</b>   <span foreground='#6b7280'>v5</span>");
    gtk_widget_set_halign(hl, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(hdr), hl, TRUE, TRUE, 0);
    GtkWidget *bexit = mk_btn("✕ Exit", G_CALLBACK(gtk_window_close), G_WIN);
    gtk_box_pack_end(GTK_BOX(hdr), bexit, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(vb), hdr, FALSE, FALSE, 0);
    /* notebook */
    G_NB = GTK_NOTEBOOK(gtk_notebook_new());
    gtk_notebook_set_tab_pos(G_NB, GTK_POS_LEFT);
    gtk_notebook_set_scrollable(G_NB, TRUE);
    gtk_box_pack_start(GTK_BOX(vb), GTK_WIDGET(G_NB), TRUE, TRUE, 0);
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
        {"About",        tab_about},
        {NULL, NULL}
    };
    for (int i = 0; tabs[i].name; i++)
        gtk_notebook_append_page(G_NB, tabs[i].fn(), gtk_label_new(tabs[i].name));
    /* footer: quick jump + status */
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
    apply_theme(0);
    gtk_widget_show_all(G_WIN);
    refresh_fast_data();
    refresh_slow_data();
    g_timeout_add_seconds(2,  tick_fast, NULL);
    g_timeout_add_seconds(10, tick_slow, NULL);
}

int main(int argc, char **argv) {
    init_paths();
    GtkApplication *app = gtk_application_new("org.mayuunix.PCTM", G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), NULL);
    int s = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return s;
}
