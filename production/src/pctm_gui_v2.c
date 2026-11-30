/* pctm_gui_v2.c — PCTM Dashboard v2 (clean rewrite)
 * 6 tabs, file-only reads, sub-200ms startup, single instance.
 */
#include <gtk/gtk.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <dirent.h>
#include <sys/stat.h>

static char D_ROOT[512], P_CKPT[600], P_LORA[600], P_LOG[600];
static char P_STOP[600], P_CONST[600];

typedef struct {
    long shard, off, step;
    double last_loss;
    int trainer_live, scan_live;
    time_t ckpt_mtime;
} LiveState;
static LiveState G;

static GtkWidget *l_step, *l_loss, *l_shard, *l_off;
static GtkWidget *l_status, *l_speed;
static GtkWidget *l_gold, *l_silver, *l_bronze, *l_scan, *l_rch;
static GtkWidget *l_model_size, *l_lora_size, *l_lora_mtime;
static GtkWidget *log_view;
static GtkWidget *statusbar;

static void init_paths(void) {
    const char *h = getenv("HOME");
    if (!h) exit(1);
    const char *pc = getenv("PCTM_HOME");
    if (pc) snprintf(D_ROOT, sizeof D_ROOT, "%s", pc);
    else snprintf(D_ROOT, sizeof D_ROOT, "%s/.local/share/pc-truth-training", h);
    snprintf(P_CKPT, sizeof P_CKPT, "%s/train.ckpt", D_ROOT);
    snprintf(P_LORA, sizeof P_LORA, "%s/grobe.lora", D_ROOT);
    snprintf(P_LOG,  sizeof P_LOG,  "%s/namek.log",  D_ROOT);
    snprintf(P_STOP, sizeof P_STOP, "%s/stop",       D_ROOT);
    snprintf(P_CONST,sizeof P_CONST,"%s/config/constitution.train.txt", D_ROOT);
}

static void read_ckpt(void) {
    FILE *f = fopen(P_CKPT, "r");
    if (!f) return;
    char line[128]; long v;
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

static void read_last_loss(void) {
    FILE *f = fopen(P_LOG, "r");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    long start = sz > 4096 ? sz - 4096 : 0;
    fseek(f, start, SEEK_SET);
    char buf[4097];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    buf[n] = 0;
    fclose(f);
    char *p = buf, *last = NULL;
    while ((p = strstr(p, "loss ")) != NULL) { last = p + 5; p += 5; }
    if (last) { double v = atof(last); if (v > 0) G.last_loss = v; }
}

static int count_dir(const char *p) {
    DIR *d = opendir(p);
    if (!d) return -1;
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d))) if (e->d_name[0] != '.') n++;
    closedir(d);
    return n;
}

static int namek_scan_alive(void) {
    DIR *d = opendir("/proc");
    if (!d) return 0;
    int found = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] < '1' || e->d_name[0] > '9') continue;
        char p[64], cmd[256] = {0};
        snprintf(p, sizeof p, "/proc/%s/comm", e->d_name);
        FILE *f = fopen(p, "r");
        if (!f) continue;
        if (fgets(cmd, sizeof cmd, f) && strstr(cmd, "namek-scan")) found = 1;
        fclose(f);
        if (found) break;
    }
    closedir(d);
    return found;
}

static void format_size(const char *p, char *out, size_t n) {
    struct stat st;
    if (stat(p, &st) != 0) { snprintf(out, n, "—"); return; }
    double s = (double)st.st_size;
    if (s >= 1e9) snprintf(out, n, "%.1f GB", s / 1e9);
    else if (s >= 1e6) snprintf(out, n, "%.1f MB", s / 1e6);
    else if (s >= 1e3) snprintf(out, n, "%.1f KB", s / 1e3);
    else snprintf(out, n, "%ld B", (long)s);
}

static void spawn(const char *cmd) {
    pid_t p = fork();
    if (p == 0) { setsid(); execl("/bin/sh", "sh", "-c", cmd, NULL); _exit(127); }
}

static void refresh_fast(void) {
    read_ckpt();
    read_last_loss();
    char b[64];
    if (l_step)  { snprintf(b, sizeof b, "%ld", G.step);  gtk_label_set_text(GTK_LABEL(l_step),  b); }
    if (l_shard) { snprintf(b, sizeof b, "%ld", G.shard); gtk_label_set_text(GTK_LABEL(l_shard), b); }
    if (l_off)   { snprintf(b, sizeof b, "%ld", G.off);   gtk_label_set_text(GTK_LABEL(l_off),   b); }
    if (l_loss)  { snprintf(b, sizeof b, "%.4f", G.last_loss); gtk_label_set_text(GTK_LABEL(l_loss), b); }
    if (l_status) {
        if (G.trainer_live)
            gtk_label_set_markup(GTK_LABEL(l_status), "<span foreground='#22c55e' weight='bold'>● TRAINING</span>");
        else
            gtk_label_set_markup(GTK_LABEL(l_status), "<span foreground='#6b7280'>○ idle</span>");
    }
    if (l_speed) {
        if (G.trainer_live) {
            long age = time(NULL) - G.ckpt_mtime;
            snprintf(b, sizeof b, "ckpt %lds ago", age);
            gtk_label_set_text(GTK_LABEL(l_speed), b);
        } else gtk_label_set_text(GTK_LABEL(l_speed), "—");
    }
}

static void refresh_slow(void) {
    char p[600];
    snprintf(p, sizeof p, "%s/shards/gold",   D_ROOT);
    int g = count_dir(p);
    snprintf(p, sizeof p, "%s/shards/silver", D_ROOT);
    int s = count_dir(p);
    snprintf(p, sizeof p, "%s/shards/bronze", D_ROOT);
    int br = count_dir(p);
    char b[256];
    if (l_gold)   { snprintf(b, sizeof b, "%d", g);  gtk_label_set_text(GTK_LABEL(l_gold),   b); }
    if (l_silver) { snprintf(b, sizeof b, "%d", s);  gtk_label_set_text(GTK_LABEL(l_silver), b); }
    if (l_bronze) { snprintf(b, sizeof b, "%d", br); gtk_label_set_text(GTK_LABEL(l_bronze), b); }

    G.scan_live = namek_scan_alive();
    if (l_scan) {
        if (G.scan_live)
            gtk_label_set_markup(GTK_LABEL(l_scan), "<span foreground='#eab308'>⚙ Scanning...</span>");
        else
            gtk_label_set_markup(GTK_LABEL(l_scan), "<span foreground='#6b7280'>Scan: idle</span>");
    }

    const char *h = getenv("HOME");
    if (l_rch && h) {
        char rp[600];
        snprintf(rp, sizeof rp, "%s/.config/rch/PAUSED_UNTIL", h);
        FILE *f = fopen(rp, "r");
        if (f) {
            long t;
            if (fscanf(f, "%ld", &t) == 1) {
                long d = t - time(NULL);
                if (d > 0) snprintf(b, sizeof b, "<span foreground='#6b7280'>RCH: paused %ldd %ldh</span>", d/86400, (d%86400)/3600);
                else snprintf(b, sizeof b, "<span foreground='#22c55e'>RCH: active</span>");
                gtk_label_set_markup(GTK_LABEL(l_rch), b);
            }
            fclose(f);
        }
    }

    char sz[64];
    if (h && l_model_size) {
        snprintf(p, sizeof p, "%s/models/smollm2-135m/model.safetensors", h);
        format_size(p, sz, sizeof sz);
        gtk_label_set_text(GTK_LABEL(l_model_size), sz);
    }
    if (l_lora_size)  { format_size(P_LORA, sz, sizeof sz); gtk_label_set_text(GTK_LABEL(l_lora_size), sz); }
    if (l_lora_mtime) {
        struct stat st;
        if (stat(P_LORA, &st) == 0) {
            char t[32];
            strftime(t, sizeof t, "%H:%M:%S", localtime(&st.st_mtime));
            gtk_label_set_text(GTK_LABEL(l_lora_mtime), t);
        }
    }
}

static gboolean tick_fast(gpointer d) { (void)d; refresh_fast(); return G_SOURCE_CONTINUE; }
static gboolean tick_slow(gpointer d) { (void)d; refresh_slow(); return G_SOURCE_CONTINUE; }

static void on_start(GtkButton *b, gpointer d)   { (void)b;(void)d; unlink(P_STOP); spawn("systemctl --user start pctm-train.service"); if(statusbar) gtk_label_set_text(GTK_LABEL(statusbar),"start requested"); }
static void on_pause(GtkButton *b, gpointer d)   { (void)b;(void)d; FILE*f=fopen(P_STOP,"w"); if(f)fclose(f); if(statusbar) gtk_label_set_text(GTK_LABEL(statusbar),"pause requested"); }
static void on_stop(GtkButton *b, gpointer d)    { (void)b;(void)d; spawn("systemctl --user stop pctm-train.service; pkill -9 -f grobe_trainer.py"); if(statusbar) gtk_label_set_text(GTK_LABEL(statusbar),"stop requested"); }
/* on_rescan removed (undefined LOG_PATH_FIX) */

/* fix: can't inline path in macro cleanly — use function */
static void on_rescan2(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "pctm scan >> %s 2>&1 &", P_LOG);
    spawn(cmd);
    if (statusbar) gtk_label_set_text(GTK_LABEL(statusbar), "rescan triggered");
}
static void on_view_log(GtkButton *b, gpointer d) {
    (void)b;(void)d;
    FILE *f = fopen(P_LOG, "r");
    if (!f || !log_view) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    long start = sz > 8192 ? sz - 8192 : 0;
    fseek(f, start, SEEK_SET);
    char buf[8193];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    buf[n] = 0;
    fclose(f);
    GtkTextBuffer *tb = gtk_text_view_get_buffer(GTK_TEXT_VIEW(log_view));
    gtk_text_buffer_set_text(tb, buf, -1);
    if (statusbar) gtk_label_set_text(GTK_LABEL(statusbar), "log refreshed");
}

static GtkWidget *mk_big(const char *label, GtkWidget **out) {
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    GtkWidget *l = gtk_label_new(label);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    GtkWidget *v = gtk_label_new("—");
    gtk_widget_set_halign(v, GTK_ALIGN_START);
    PangoAttrList *al = pango_attr_list_new();
    pango_attr_list_insert(al, pango_attr_scale_new(2.2));
    pango_attr_list_insert(al, pango_attr_weight_new(PANGO_WEIGHT_BOLD));
    gtk_label_set_attributes(GTK_LABEL(v), al);
    pango_attr_list_unref(al);
    gtk_box_pack_start(GTK_BOX(box), l, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), v, FALSE, FALSE, 0);
    *out = v;
    return box;
}

static GtkWidget *tab_dashboard(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 16);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h), "<span size='x-large' weight='bold'>PCTM — Training</span>");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 48);
    gtk_grid_set_row_spacing(GTK_GRID(g), 16);
    gtk_grid_attach(GTK_GRID(g), mk_big("Step",   &l_step),  0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Loss",   &l_loss),  1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Shard",  &l_shard), 0, 1, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Offset", &l_off),   1, 1, 1, 1);
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    GtkWidget *s = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 16);
    l_status = gtk_label_new("—");
    l_speed = gtk_label_new("—");
    gtk_box_pack_start(GTK_BOX(s), l_status, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(s), l_speed, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), s, FALSE, FALSE, 0);
    return v;
}

static GtkWidget *tab_training(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h), "<span size='large' weight='bold'>Training control</span>");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *bs = gtk_button_new_with_label("▶ Start");
    GtkWidget *bp = gtk_button_new_with_label("⏸ Pause");
    GtkWidget *bt = gtk_button_new_with_label("⏹ Stop");
    GtkWidget *bl = gtk_button_new_with_label("View log");
    GtkWidget *br = gtk_button_new_with_label("Rescan corpus");
    g_signal_connect(bs, "clicked", G_CALLBACK(on_start),  NULL);
    g_signal_connect(bp, "clicked", G_CALLBACK(on_pause),  NULL);
    g_signal_connect(bt, "clicked", G_CALLBACK(on_stop),   NULL);
    g_signal_connect(bl, "clicked", G_CALLBACK(on_view_log), NULL);
    g_signal_connect(br, "clicked", G_CALLBACK(on_rescan2),  NULL);
    gtk_box_pack_start(GTK_BOX(r), bs, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), bp, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), bt, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), bl, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), br, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    gtk_widget_set_vexpand(sw, TRUE);
    log_view = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(log_view), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(log_view), TRUE);
    gtk_container_add(GTK_CONTAINER(sw), log_view);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    return v;
}

static GtkWidget *tab_corpus(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h), "<span size='large' weight='bold'>Corpus</span>");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 48);
    gtk_grid_set_row_spacing(GTK_GRID(g), 8);
    gtk_grid_attach(GTK_GRID(g), mk_big("Gold",   &l_gold),   0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Silver", &l_silver), 1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(g), mk_big("Bronze", &l_bronze), 2, 0, 1, 1);
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    GtkWidget *s = gtk_separator_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_box_pack_start(GTK_BOX(v), s, FALSE, FALSE, 8);
    l_scan = gtk_label_new(NULL);
    l_rch = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(l_scan), "<span foreground='#6b7280'>Scan: —</span>");
    gtk_label_set_markup(GTK_LABEL(l_rch), "<span foreground='#6b7280'>RCH: —</span>");
    gtk_widget_set_halign(l_scan, GTK_ALIGN_START);
    gtk_widget_set_halign(l_rch, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l_scan, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), l_rch,  FALSE, FALSE, 0);
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *br = gtk_button_new_with_label("Rescan corpus");
    g_signal_connect(br, "clicked", G_CALLBACK(on_rescan2), NULL);
    gtk_box_pack_start(GTK_BOX(r), br, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    return v;
}

static GtkWidget *tab_model(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h), "<span size='large' weight='bold'>Model</span>");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    GtkWidget *g = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(g), 16);
    gtk_grid_set_row_spacing(GTK_GRID(g), 8);
    const char *labs[] = {"Base model", "grobe.lora", "LoRA mtime"};
    GtkWidget **t[] = {&l_model_size, &l_lora_size, &l_lora_mtime};
    for (int i = 0; i < 3; i++) {
        GtkWidget *l = gtk_label_new(labs[i]);
        gtk_widget_set_halign(l, GTK_ALIGN_START);
        GtkWidget *w = gtk_label_new("—");
        gtk_label_set_selectable(GTK_LABEL(w), TRUE);
        gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(g), l, 0, i, 1, 1);
        gtk_grid_attach(GTK_GRID(g), w, 1, i, 1, 1);
        *t[i] = w;
    }
    gtk_box_pack_start(GTK_BOX(v), g, FALSE, FALSE, 0);
    return v;
}

static GtkWidget *tab_chat(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h), "<span size='large' weight='bold'>Chat / Test inference</span>");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    GtkWidget *info = gtk_label_new("Requires namek-chat + a compatible model.\nGrobe.lora ready for testing after ~10,000 steps.");
    gtk_widget_set_halign(info, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), info, FALSE, FALSE, 0);
    return v;
}

static GtkWidget *tab_about(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(v), 24);
    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h),
        "<span size='x-large' weight='bold'>NAMEK</span>\n"
        "<span size='medium'>Neural Architecture for Model Education, Knowledge and Training</span>\n"
        "<span size='small' foreground='#6b7280'>v2.0 · PCTM UI rewrite · MXFDL-1.0</span>");
    gtk_label_set_xalign(GTK_LABEL(h), 0.0f);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    GtkWidget *s = gtk_separator_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_box_pack_start(GTK_BOX(v), s, FALSE, FALSE, 8);
    GtkWidget *d = gtk_label_new(
        "Local-first AI training for the MayuuniX ecosystem.\n"
        "Trains Grobe (SmolLM2-135M + LoRA rank 32) on your own corpus.\n"
        "No telemetry, no cloud, no external service.\n\n"
        "Built by Mayuu Fidelis Mthethwa, South Africa.\n"
        "Runs on a 2010 Intel i3 M380 with no AVX.");
    gtk_label_set_xalign(GTK_LABEL(d), 0.0f);
    gtk_box_pack_start(GTK_BOX(v), d, FALSE, FALSE, 0);
    return v;
}

static void on_activate(GtkApplication *app, gpointer ud) {
    (void)ud;
    GtkWidget *win = gtk_application_window_new(app);
    gtk_window_set_title(GTK_WINDOW(win), "PCTM — Training");
    gtk_window_set_default_size(GTK_WINDOW(win), 900, 640);
    gtk_window_set_position(GTK_WINDOW(win), GTK_WIN_POS_CENTER);
    gtk_window_set_icon_name(GTK_WINDOW(win), "pctm-gui");
    GtkWidget *vb = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(GTK_CONTAINER(win), vb);
    GtkWidget *nb = gtk_notebook_new();
    gtk_notebook_set_tab_pos(GTK_NOTEBOOK(nb), GTK_POS_LEFT);
    gtk_notebook_set_scrollable(GTK_NOTEBOOK(nb), TRUE);
    gtk_box_pack_start(GTK_BOX(vb), nb, TRUE, TRUE, 0);
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_dashboard(), gtk_label_new("Dashboard"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_training(),  gtk_label_new("Training"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_corpus(),    gtk_label_new("Corpus"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_model(),     gtk_label_new("Model"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_chat(),      gtk_label_new("Chat"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_about(),     gtk_label_new("About"));
    statusbar = gtk_label_new("ready");
    gtk_widget_set_halign(statusbar, GTK_ALIGN_START);
    gtk_widget_set_margin_start(statusbar, 12);
    gtk_widget_set_margin_top(statusbar, 4);
    gtk_widget_set_margin_bottom(statusbar, 4);
    gtk_box_pack_start(GTK_BOX(vb), statusbar, FALSE, FALSE, 0);
    // Dark theme CSS
    GtkCssProvider *css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(css,
        "window { background-color: #0d1117; }"
        "notebook { background-color: #0d1117; }"
        "notebook header { background-color: #161b22; border-right: 1px solid #30363d; }"
        "notebook header tab { padding: 10px 16px; color: #8b949e; border-bottom: 1px solid #30363d; min-width: 140px; }"
        "notebook header tab:hover { color: #c9d1d9; background-color: #21262d; }"
        "notebook header tab:checked { color: #58a6ff; background-color: #0d1117; border-left: 3px solid #58a6ff; font-weight: bold; }"
        "notebook stack { background-color: #0d1117; }"
        "label { color: #c9d1d9; }"
        "button { background-color: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 12px; border-radius: 4px; }"
        "button:hover { background-color: #30363d; }"
        "textview { background-color: #0d1117; color: #c9d1d9; font-family: monospace; }"
        , -1, NULL);
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(),
        GTK_STYLE_PROVIDER(css),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(css);

    // Engine status in statusbar (checked once at startup)
    if (statusbar) {
        char nc[16], sg[16], ll[16], tk[16];
        snprintf(nc, sizeof nc, "%s", system("command -v namek-chat >/dev/null 2>&1") == 0 ? "\xe2\x9c\x93" : "\xe2\x9c\x97");
        snprintf(sg, sizeof sg, "%s", system("command -v sage >/dev/null 2>&1") == 0 ? "\xe2\x9c\x93" : "\xe2\x9c\x97");
        snprintf(ll, sizeof ll, "%s", system("command -v llamafile >/dev/null 2>&1") == 0 ? "\xe2\x9c\x93" : "\xe2\x9c\x97");
        snprintf(tk, sizeof tk, "%s",
            system("test -x \"$HOME/train_env/bin/python\" && \"$HOME/train_env/bin/python\" -c 'import torch' >/dev/null 2>&1") == 0 ? "\xe2\x9c\x93" : "\xe2\x9c\x97");
        char eng[256];
        snprintf(eng, sizeof eng,
            "Engines:  namek-chat %s  \xc2\xb7  sage %s  \xc2\xb7  llamafile %s  \xc2\xb7  torch %s",
            nc, sg, ll, tk);
        gtk_label_set_text(GTK_LABEL(statusbar), eng);
    }

    gtk_widget_show_all(win);
    refresh_fast();
    g_timeout_add_seconds(2, tick_fast, NULL);
    g_timeout_add_seconds(5, tick_slow, NULL);
    refresh_slow();
}

int main(int argc, char **argv) {
    init_paths();
    GtkApplication *app = gtk_application_new("org.mayuunix.PCTM", G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), NULL);
    int s = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return s;
}
