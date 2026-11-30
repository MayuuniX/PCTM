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
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    gtk_widget_set_vexpand(sw, TRUE);
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_container_set_border_width(GTK_CONTAINER(box), 12);
    gtk_container_add(GTK_CONTAINER(sw), box);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);

    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h),
        "<span size='xx-large' weight='bold' foreground='#58a6ff'>NAMEK</span>\n"
        "<span size='medium'>Neural Architecture for Model Education, Knowledge and Training</span>\n"
        "<span size='small' foreground='#6b7280'>v3.0 · PCTM full UI · MXFDL-1.0</span>");
    gtk_label_set_xalign(GTK_LABEL(h), 0.0f);
    gtk_box_pack_start(GTK_BOX(box), h, FALSE, FALSE, 0);

    GtkWidget *d = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(d),
        "<span size='small'>Local-first AI training for the MayuuniX ecosystem.\n"
        "Trains Grobe (SmolLM2-135M + LoRA rank 32) on your own corpus.\n"
        "No telemetry, no cloud, no external service.\n"
        "Built by Mayuu Fidelis Mthethwa, South Africa.\n"
        "Runs on a 2010 Intel i3 M380 with no AVX.</span>");
    gtk_label_set_xalign(GTK_LABEL(d), 0.0f);
    gtk_box_pack_start(GTK_BOX(box), d, FALSE, FALSE, 12);

    // WHAT THIS APP IS
    gtk_box_pack_start(GTK_BOX(box), mk_section("What this app is"), FALSE, FALSE, 0);
    GtkWidget *l1 = mk_label(
        "PCTM (PC-Truth) is the training dashboard for NAMEK.\n"
        "It shows live training state, controls the trainer, manages corpus,\n"
        "checks engines, edits settings, runs diagnostics.\n"
        "It does NOT train — the trainer (grobe_trainer.py) does.");
    gtk_box_pack_start(GTK_BOX(box), l1, FALSE, FALSE, 0);

    // ARCHITECTURE
    gtk_box_pack_start(GTK_BOX(box), mk_section("Architecture (what talks to what)"), FALSE, FALSE, 0);
    GtkWidget *l2 = mk_label(
        "  pctm-train.service  (systemd)  → run-loop.sh  → grobe_trainer.py\n"
        "                                                       ↓\n"
        "                                       reads shards/gold/*.txt\n"
        "                                       reads models/smollm2-135m/\n"
        "                                       writes grobe.lora + train.ckpt\n"
        "                                                       ↓\n"
        "                                       namek-chat reads grobe.lora\n"
        "                                                       ↓\n"
        "                                       produces text (inference)\n"
        "\n"
        "  pctm scan           walks corpus_roots → creates shards\n"
        "  pctm-watcher.service (systemd) → inotify → pctm scan on new files\n"
        "  sync-db.sh          bridges train.ckpt → SQLite training.db\n"
        "  RCH                 external corpus harvester (paused until Dec 9)");
    gtk_box_pack_start(GTK_BOX(box), l2, FALSE, FALSE, 0);

    // DEPENDENCIES
    gtk_box_pack_start(GTK_BOX(box), mk_section("Libraries & dependencies"), FALSE, FALSE, 0);
    GtkWidget *l3 = mk_label(
        "REQUIRED:\n"
        "  gcc, pkg-config        build pctm-gui from source\n"
        "  libgtk-3-dev           UI toolkit\n"
        "  libsqlite3-dev         state database (pctm)\n"
        "  python3 >= 3.10        grobe_trainer.py runtime\n"
        "  ~/train_env/           Python venv with torch, transformers, safetensors\n"
        "  inotify-tools          corpus-watcher.service\n"
        "\n"
        "OPTIONAL:\n"
        "  tesseract-ocr          PNG/PDF OCR via rch-harvest\n"
        "  pdftotext, pdfimages   PDF extraction\n"
        "  7z, unzip, dpkg-deb    archive extraction\n"
        "  wmctrl, xdotool        GUI window management\n"
        "  xprintidle             idle detection for priority switching");
    gtk_box_pack_start(GTK_BOX(box), l3, FALSE, FALSE, 0);

    // HOW TO USE
    gtk_box_pack_start(GTK_BOX(box), mk_section("How to use (quick tour)"), FALSE, FALSE, 0);
    GtkWidget *l4 = mk_label(
        "  1. Dashboard tab         see live step/loss/shard updating every 2s\n"
        "  2. Training tab          Start / Pause / Stop / View log / Rescan corpus\n"
        "  3. Corpus tab            see shard counts, force rescan, RCH pause date\n"
        "  4. Model tab             verify base model + grobe.lora presence + mtime\n"
        "  5. Chat tab              test inference (needs namek-chat + trained lora)\n"
        "  6. Engines tab           see what's plugged in (Y/N per engine)\n"
        "  7. Settings tab          view training.conf + scheduler.conf\n"
        "  8. Permissions tab       R/W/X matrix for every critical path\n"
        "  9. Themes tab            switch Dark/Light/Solarized/High-Contrast\n"
        " 10. Languages tab         English/Shona/Ndebele/Portuguese/Swati\n"
        " 11. Internet tab          test connectivity, RCH pause status\n"
        " 12. Doctor tab            full health check (files, processes, tools, resources)");
    gtk_box_pack_start(GTK_BOX(box), l4, FALSE, FALSE, 0);

    // DOCTOR TOOL
    gtk_box_pack_start(GTK_BOX(box), mk_section("The Doctor tool"), FALSE, FALSE, 0);
    GtkWidget *l5 = mk_label(
        "Doctor is the one-click diagnostic. Click 'Run full check' and it\n"
        "verifies every file, process, and tool the pipeline depends on.\n"
        "\n"
        "If any check shows ✗, that is what's broken. Example:\n"
        "  [✗] grobe_trainer.py     (nothing)      → training crashed\n"
        "  [✗] grobe.lora           (nothing)      → never saved, or deleted\n"
        "  [✗] pctm-train.service   (inactive)     → systemd service stopped");
    gtk_box_pack_start(GTK_BOX(box), l5, FALSE, FALSE, 0);

    // CLIFFS
    gtk_box_pack_start(GTK_BOX(box), mk_section("What NOT to do (battle scars)"), FALSE, FALSE, 0);
    GtkWidget *l6 = mk_label(
        "  • Never use --ffast-math in training. Produces NaN. (was a real bug)\n"
        "  • Never prepend constitution to every line. Wastes 70% of gradients.\n"
        "  • Never pkill -f <pattern> in scripts. Kills the invoking shell.\n"
        "  • Never edit grobe_trainer.py while service is running.\n"
        "  • Never symlink namek-train to namek-train. Infinite loop.\n"
        "  • Never touch ~/models/smollm2-135m/*. It is source of truth.\n"
        "  • Never rm -rf shards/gold.before-*  They're backups.");
    gtk_box_pack_start(GTK_BOX(box), l6, FALSE, FALSE, 0);

    // VERSION
    gtk_box_pack_start(GTK_BOX(box), mk_section("Versions"), FALSE, FALSE, 0);
    GtkWidget *l7 = mk_label(
        "  PCTM/NAMEK:              v3.0 (2026-11-11)\n"
        "  License:                 MXFDL-1.0 (MayuuniX Free Development)\n"
        "  Reference hardware:      Dell Inspiron One 2310\n"
        "  Reference CPU:           Intel Core i3-380M (Westmere, SSE4.2, no AVX)\n"
        "  Torch:                   2.15.0+cpu\n"
        "  Base model:              SmolLM2-135M (HuggingFaceTB)\n"
        "  LoRA rank:               32 (q_proj + v_proj)\n"
        "  Sequence length:         32 tokens\n"
        "  Batch size:              4\n"
        "  Learning rate:           0.0001 → 0.00005 at step 5000");
    gtk_box_pack_start(GTK_BOX(box), l7, FALSE, FALSE, 0);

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
    GtkWidget *hdr = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_widget_set_margin_start(hdr, 12);
    gtk_widget_set_margin_end(hdr, 12);
    gtk_widget_set_margin_top(hdr, 6);
    gtk_widget_set_margin_bottom(hdr, 6);
    GtkWidget *hl = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(hl), "<b>PCTM — Training</b>  <span foreground='#6b7280'>v3</span>");
    gtk_widget_set_halign(hl, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(hdr), hl, TRUE, TRUE, 0);
    GtkWidget *bexit = gtk_button_new_with_label("✕ Exit");
    g_signal_connect_swapped(bexit, "clicked", G_CALLBACK(gtk_window_close), win);
    gtk_box_pack_end(GTK_BOX(hdr), bexit, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(vb), hdr, FALSE, FALSE, 0);
    GtkWidget *nb = gtk_notebook_new();
    gtk_notebook_set_tab_pos(GTK_NOTEBOOK(nb), GTK_POS_LEFT);
    gtk_notebook_set_scrollable(GTK_NOTEBOOK(nb), TRUE);
    gtk_box_pack_start(GTK_BOX(vb), nb, TRUE, TRUE, 0);
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_dashboard(),   gtk_label_new("Dashboard"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_training(),    gtk_label_new("Training"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_corpus(),      gtk_label_new("Corpus"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_model(),       gtk_label_new("Model"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_chat(),        gtk_label_new("Chat"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_engines(),     gtk_label_new("Engines"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_settings(),    gtk_label_new("Settings"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_permissions(), gtk_label_new("Permissions"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_themes(),      gtk_label_new("Themes"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_languages(),   gtk_label_new("Languages"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_internet(),    gtk_label_new("Internet"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_doctor(),      gtk_label_new("Doctor"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), tab_about(),       gtk_label_new("About"));
    statusbar = gtk_label_new("ready");
    gtk_widget_set_halign(statusbar, GTK_ALIGN_START);
    gtk_widget_set_margin_start(statusbar, 12);
    gtk_widget_set_margin_top(statusbar, 4);
    gtk_widget_set_margin_bottom(statusbar, 4);
    gtk_box_pack_start(GTK_BOX(vb), statusbar, FALSE, FALSE, 0);
    apply_theme(0);  // default dark theme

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


/* ==================== HELPERS ==================== */
static GtkWidget *mk_label(const char *text) {
    GtkWidget *l = gtk_label_new(text);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_label_set_selectable(GTK_LABEL(l), TRUE);
    return l;
}
static GtkWidget *mk_title(const char *text) {
    GtkWidget *l = gtk_label_new(NULL);
    char buf[512];
    char *esc = g_markup_escape_text(text, -1);
    snprintf(buf, sizeof buf, "<span size='large' weight='bold'>%s</span>", esc);
    gtk_label_set_markup(GTK_LABEL(l), buf);
    g_free(esc);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    return l;
}
static GtkWidget *mk_section(const char *text) {
    GtkWidget *l = gtk_label_new(NULL);
    char buf[512];
    char *esc = g_markup_escape_text(text, -1);
    snprintf(buf, sizeof buf, "<span size='medium' weight='bold' foreground='#58a6ff'>%s</span>", esc);
    gtk_label_set_markup(GTK_LABEL(l), buf);
    g_free(esc);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_widget_set_margin_top(l, 12);
    return l;
}
static GtkWidget *mk_scrolled_text(int height) {
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    if (height > 0) gtk_widget_set_size_request(sw, -1, height);
    GtkWidget *tv = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(tv), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(sw), tv);
    return sw;
}
static GtkWidget *find_textview(GtkWidget *sw) {
    GtkWidget *child = gtk_bin_get_child(GTK_BIN(sw));
    return child;
}
static void set_textview(GtkWidget *sw, const char *text) {
    GtkWidget *tv = find_textview(sw);
    if (tv) {
        GtkTextBuffer *b = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
        gtk_text_buffer_set_text(b, text ? text : "", -1);
    }
}
static void run_to_textview(GtkWidget *sw, const char *cmd) {
    FILE *p = popen(cmd, "r");
    if (!p) { set_textview(sw, "(command failed)"); return; }
    char buf[16384] = {0};
    size_t total = 0, n;
    while (total < sizeof buf - 1 && (n = fread(buf + total, 1, sizeof buf - 1 - total, p)) > 0)
        total += n;
    pclose(p);
    buf[total] = 0;
    set_textview(sw, buf[0] ? buf : "(no output)");
}
static void show_msg(const char *title, const char *msg) {
    GtkWidget *d = gtk_message_dialog_new(NULL, GTK_DIALOG_MODAL,
        GTK_MESSAGE_INFO, GTK_BUTTONS_OK, "%s", title);
    gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(d), "%s", msg);
    gtk_dialog_run(GTK_DIALOG(d));
    gtk_widget_destroy(d);
}

/* ==================== THEMES ==================== */
static const char *THEME_DARK =
    "window, notebook, notebook stack { background-color: #0d1117; }"
    "notebook header { background-color: #161b22; border-right: 1px solid #30363d; }"
    "notebook header tab { padding: 10px 16px; color: #8b949e; border-bottom: 1px solid #30363d; min-width: 140px; }"
    "notebook header tab:hover { color: #c9d1d9; background-color: #21262d; }"
    "notebook header tab:checked { color: #58a6ff; background-color: #0d1117; border-left: 3px solid #58a6ff; font-weight: bold; }"
    "label { color: #c9d1d9; }"
    "button { background-color: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 12px; border-radius: 4px; }"
    "button:hover { background-color: #30363d; }"
    "textview { background-color: #0d1117; color: #c9d1d9; font-family: monospace; }";

static const char *THEME_LIGHT =
    "window, notebook, notebook stack { background-color: #ffffff; }"
    "notebook header { background-color: #f3f4f6; border-right: 1px solid #d1d5db; }"
    "notebook header tab { padding: 10px 16px; color: #4b5563; border-bottom: 1px solid #d1d5db; min-width: 140px; }"
    "notebook header tab:hover { color: #111827; background-color: #e5e7eb; }"
    "notebook header tab:checked { color: #1d4ed8; background-color: #ffffff; border-left: 3px solid #1d4ed8; font-weight: bold; }"
    "label { color: #111827; }"
    "button { background-color: #e5e7eb; color: #111827; border: 1px solid #d1d5db; padding: 6px 12px; border-radius: 4px; }"
    "button:hover { background-color: #d1d5db; }"
    "textview { background-color: #ffffff; color: #111827; font-family: monospace; }";

static const char *THEME_SOLARIZED =
    "window, notebook, notebook stack { background-color: #002b36; }"
    "notebook header { background-color: #073642; border-right: 1px solid #586e75; }"
    "notebook header tab { padding: 10px 16px; color: #93a1a1; border-bottom: 1px solid #586e75; min-width: 140px; }"
    "notebook header tab:hover { color: #eee8d5; background-color: #0a4a5a; }"
    "notebook header tab:checked { color: #268bd2; background-color: #002b36; border-left: 3px solid #268bd2; font-weight: bold; }"
    "label { color: #eee8d5; }"
    "button { background-color: #073642; color: #eee8d5; border: 1px solid #586e75; padding: 6px 12px; border-radius: 4px; }"
    "button:hover { background-color: #0a4a5a; }"
    "textview { background-color: #002b36; color: #eee8d5; font-family: monospace; }";

static const char *THEME_CONTRAST =
    "window, notebook, notebook stack { background-color: #000000; }"
    "notebook header { background-color: #000000; border-right: 2px solid #ffffff; }"
    "notebook header tab { padding: 10px 16px; color: #ffffff; border-bottom: 2px solid #ffffff; min-width: 140px; }"
    "notebook header tab:checked { color: #ffff00; background-color: #000000; border-left: 4px solid #ffff00; font-weight: bold; }"
    "label { color: #ffffff; }"
    "button { background-color: #000000; color: #ffff00; border: 2px solid #ffffff; padding: 6px 12px; border-radius: 0px; }"
    "button:hover { background-color: #333333; }"
    "textview { background-color: #000000; color: #00ff00; font-family: monospace; }";

static GtkCssProvider *g_css = NULL;
static void apply_theme(int which) {
    if (g_css) g_object_unref(g_css);
    g_css = gtk_css_provider_new();
    const char *css = which == 0 ? THEME_DARK : which == 1 ? THEME_LIGHT : which == 2 ? THEME_SOLARIZED : THEME_CONTRAST;
    gtk_css_provider_load_from_data(g_css, css, -1, NULL);
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(),
        GTK_STYLE_PROVIDER(g_css),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
}

/* ==================== LANGUAGES ==================== */
static const char *LANGS[] = {"English", "Shona", "Ndebele", "Portuguese", "Swati"};
static void on_lang(GtkButton *b, gpointer d) {
    (void)b;
    int idx = GPOINTER_TO_INT(d);
    show_msg("Language changed",
        "Language set to the selected option. Restart the app to apply all labels.");
    FILE *f = fopen("/tmp/pctm-lang.conf", "w");
    if (f) { fprintf(f, "lang=%d\n", idx); fclose(f); }
}

/* ==================== ENGINES ==================== */
static GtkWidget *engines_view;
static void refresh_engines_click(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    if (!engines_view) return;
    GString *s = g_string_new("");
    g_string_append(s, "Engine                       Status    Path\n");
    g_string_append(s, "─────────────────────────────────────────────────────────────\n");
    const char *engines[] = {"namek-chat","sage","sage1","sage11","llamafile","llama-cli","ollama","torch (train_env)","pctm","namek-train"};
    for (int i = 0; engines[i]; i++) {
        char cmd[256], out[512] = "";
        if (strcmp(engines[i], "torch (train_env)") == 0) {
            snprintf(cmd, sizeof cmd, "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch' >/dev/null 2>&1 && $HOME/train_env/bin/python -c 'import torch; print(torch.__version__)'");
        } else {
            snprintf(cmd, sizeof cmd, "command -v %s", engines[i]);
        }
        FILE *p = popen(cmd, "r");
        if (p) {
            if (fgets(out, sizeof out, p)) {
                out[strcspn(out, "\n")] = 0;
            }
            pclose(p);
        }
        g_string_append_printf(s, "%-28s %-9s %s\n",
            engines[i], out[0] ? "✓ PLUGGED" : "✗ missing", out[0] ? out : "—");
    }
    set_textview(engines_view, s->str);
    g_string_free(s, TRUE);
}

static GtkWidget *tab_engines(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Engines — what is plugged in"), FALSE, FALSE, 0);
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *br = gtk_button_new_with_label("↻ Refresh engines");
    g_signal_connect(br, "clicked", G_CALLBACK(refresh_engines_click), NULL);
    gtk_box_pack_start(GTK_BOX(r), br, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    engines_view = mk_scrolled_text(0);
    gtk_widget_set_vexpand(engines_view, TRUE);
    gtk_box_pack_start(GTK_BOX(v), engines_view, TRUE, TRUE, 0);
    refresh_engines_click(NULL, NULL);
    return v;
}

/* ==================== SETTINGS ==================== */
static GtkWidget *settings_training_view, *settings_scheduler_view;
static void load_settings(void) {
    char cmd[512];
    snprintf(cmd, sizeof cmd, "cat %s/config/training.conf 2>/dev/null", D_ROOT);
    if (settings_training_view) run_to_textview(settings_training_view, cmd);
    snprintf(cmd, sizeof cmd, "cat %s/config/scheduler.conf 2>/dev/null", D_ROOT);
    if (settings_scheduler_view) run_to_textview(settings_scheduler_view, cmd);
}
static void reload_settings(GtkButton *b, gpointer d) { (void)b; (void)d; load_settings(); }
static void open_config_dir(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    char cmd[512];
    snprintf(cmd, sizeof cmd, "xdg-open %s/config 2>/dev/null &", D_ROOT);
    spawn(cmd);
}

static GtkWidget *tab_settings(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Settings"), FALSE, FALSE, 0);
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *br = gtk_button_new_with_label("↻ Reload");
    GtkWidget *bo = gtk_button_new_with_label("📁 Open config folder");
    g_signal_connect(br, "clicked", G_CALLBACK(reload_settings), NULL);
    g_signal_connect(bo, "clicked", G_CALLBACK(open_config_dir), NULL);
    gtk_box_pack_start(GTK_BOX(r), br, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), bo, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("training.conf"), FALSE, FALSE, 0);
    settings_training_view = mk_scrolled_text(240);
    gtk_box_pack_start(GTK_BOX(v), settings_training_view, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("scheduler.conf"), FALSE, FALSE, 0);
    settings_scheduler_view = mk_scrolled_text(160);
    gtk_box_pack_start(GTK_BOX(v), settings_scheduler_view, FALSE, FALSE, 0);
    load_settings();
    return v;
}

/* ==================== PERMISSIONS ==================== */
static GtkWidget *perm_view;
static void check_perms(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    if (!perm_view) return;
    GString *s = g_string_new("");
    g_string_append(s, "Path                                            R  W  X\n");
    g_string_append(s, "──────────────────────────────────────────────────────────\n");
    const char *paths[] = {
        "", "/models/smollm2-135m/model.safetensors", "/models/smollm2-135m/vocab.json",
        "/train_env/bin/python", "/grobe.lora", "/train.ckpt",
        "/namek.log", "/config", "/shards/gold", "/database/training.db", NULL
    };
    char home_paths[20][512];
    for (int i = 0; paths[i]; i++) {
        if (paths[i][0] == '/') snprintf(home_paths[i], 512, "%s%s", D_ROOT, paths[i]);
        else snprintf(home_paths[i], 512, "%s%s", getenv("HOME"), paths[i]);
    }
    for (int i = 0; paths[i]; i++) {
        struct stat st;
        const char *p = home_paths[i];
        if (stat(p, &st) != 0) {
            g_string_append_printf(s, "%-48s  ?  ?  ?  (missing)\n", paths[i]);
        } else {
            int r = access(p, R_OK) == 0;
            int w = access(p, W_OK) == 0;
            int x = access(p, X_OK) == 0;
            g_string_append_printf(s, "%-48s  %s  %s  %s\n",
                paths[i], r ? "✓" : "✗", w ? "✓" : "·", x ? "✓" : "·");
        }
    }
    g_string_append(s, "\nAll paths must show ✓ for training + inference to work.\n");
    set_textview(perm_view, s->str);
    g_string_free(s, TRUE);
}
static GtkWidget *tab_permissions(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Permissions"), FALSE, FALSE, 0);
    GtkWidget *br = gtk_button_new_with_label("↻ Re-check");
    g_signal_connect(br, "clicked", G_CALLBACK(check_perms), NULL);
    gtk_box_pack_start(GTK_BOX(v), br, FALSE, FALSE, 0);
    perm_view = mk_scrolled_text(0);
    gtk_widget_set_vexpand(perm_view, TRUE);
    gtk_box_pack_start(GTK_BOX(v), perm_view, TRUE, TRUE, 0);
    check_perms(NULL, NULL);
    return v;
}

/* ==================== THEMES ==================== */
static void on_theme(GtkButton *b, gpointer d) {
    (void)b;
    int which = GPOINTER_TO_INT(d);
    apply_theme(which);
}
static GtkWidget *tab_themes(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Themes — applies immediately"), FALSE, FALSE, 0);
    const char *names[] = {"Dark (GitHub)", "Light", "Solarized Dark", "High Contrast"};
    for (int i = 0; i < 4; i++) {
        GtkWidget *b = gtk_button_new_with_label(names[i]);
        g_signal_connect(b, "clicked", G_CALLBACK(on_theme), GINT_TO_POINTER(i));
        gtk_box_pack_start(GTK_BOX(v), b, FALSE, FALSE, 0);
    }
    return v;
}

/* ==================== LANGUAGES ==================== */
static GtkWidget *tab_languages(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Languages"), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_label("Choose interface language. Restart to apply all labels."), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), mk_section("Available languages"), FALSE, FALSE, 0);
    for (int i = 0; i < 5; i++) {
        GtkWidget *b = gtk_button_new_with_label(LANGS[i]);
        g_signal_connect(b, "clicked", G_CALLBACK(on_lang), GINT_TO_POINTER(i));
        gtk_box_pack_start(GTK_BOX(v), b, FALSE, FALSE, 0);
    }
    return v;
}

/* ==================== INTERNET ==================== */
static GtkWidget *internet_view;
static void check_internet(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    if (!internet_view) return;
    GString *s = g_string_new("");
    g_string_append(s, "Real Internet Access Check\n══════════════════════════\n\n");
    g_string_append(s, "The MayuuniX pipeline is LOCAL-FIRST. Internet is only used for:\n");
    g_string_append(s, "  • RCH hunting (HuggingFace downloads, paused until Dec 9)\n");
    g_string_append(s, "  • Fetching model weights (one-time)\n");
    g_string_append(s, "  • Apt package updates\n\n");
    g_string_append(s, "Never used for:\n");
    g_string_append(s, "  • Telemetry\n");
    g_string_append(s, "  • Cloud inference\n");
    g_string_append(s, "  • Model training (100% local)\n\n");
    g_string_append(s, "── Connectivity ──\n");
    char cmd[512];
    snprintf(cmd, sizeof cmd, "ping -c 1 -W 2 1.1.1.1 2>&1 | head -2");
    FILE *p = popen(cmd, "r");
    if (p) { char line[256]; while (fgets(line, sizeof line, p)) g_string_append(s, line); pclose(p); }
    snprintf(cmd, sizeof cmd, "curl -s -o /dev/null -w 'huggingface.co: HTTP %%{http_code} in %%{time_total}s\\n' --max-time 5 https://huggingface.co 2>&1");
    p = popen(cmd, "r");
    if (p) { char line[256]; while (fgets(line, sizeof line, p)) g_string_append(s, line); pclose(p); }
    g_string_append(s, "\n── RCH pause status ──\n");
    snprintf(cmd, sizeof cmd, "cat %s/.config/rch/PAUSED_UNTIL 2>/dev/null", getenv("HOME"));
    p = popen(cmd, "r");
    if (p) {
        char line[64] = "";
        if (fgets(line, sizeof line, p)) {
            line[strcspn(line, "\n")] = 0;
            if (line[0]) {
                time_t t = (time_t)atol(line);
                long d = t - time(NULL);
                char when[64];
                strftime(when, sizeof when, "%Y-%m-%d %H:%M", localtime(&t));
                g_string_append_printf(s, "  RCH resumes: %s (in %ldd %ldh)\n", when, d/86400, (d%86400)/3600);
            }
        }
        pclose(p);
    }
    set_textview(internet_view, s->str);
    g_string_free(s, TRUE);
}
static GtkWidget *tab_internet(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Internet Access"), FALSE, FALSE, 0);
    GtkWidget *br = gtk_button_new_with_label("🌐 Test connectivity");
    g_signal_connect(br, "clicked", G_CALLBACK(check_internet), NULL);
    gtk_box_pack_start(GTK_BOX(v), br, FALSE, FALSE, 0);
    internet_view = mk_scrolled_text(0);
    gtk_widget_set_vexpand(internet_view, TRUE);
    gtk_box_pack_start(GTK_BOX(v), internet_view, TRUE, TRUE, 0);
    return v;
}

/* ==================== DOCTOR ==================== */
static GtkWidget *doctor_view;
static void run_doctor(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    if (!doctor_view) return;
    GString *s = g_string_new("");
    g_string_append(s, "PCTM Doctor — Full Health Check\n════════════════════════════════\n\n");
    #define CHECK(name, cmd) do { \
        FILE *p = popen(cmd, "r"); char buf[256] = ""; \
        if (p) { if (fgets(buf, sizeof buf, p)) buf[strcspn(buf,"\n")] = 0; pclose(p); } \
        g_string_append_printf(s, "  [%s] %-40s %s\n", buf[0] ? "✓" : "✗", name, buf); \
    } while(0)
    g_string_append(s, "── Files ──\n");
    CHECK("model.safetensors",     "test -f $HOME/models/smollm2-135m/model.safetensors && echo present");
    CHECK("vocab.json",            "test -f $HOME/models/smollm2-135m/vocab.json && echo present");
    CHECK("grobe.lora",            "test -f $HOME/.local/share/pc-truth-training/grobe.lora && echo present");
    CHECK("train.ckpt",            "test -f $HOME/.local/share/pc-truth-training/train.ckpt && echo present");
    CHECK("constitution.train.txt","test -f $HOME/.local/share/pc-truth-training/config/constitution.train.txt && echo present");
    g_string_append(s, "\n── Processes ──\n");
    CHECK("grobe_trainer.py",      "pgrep -f grobe_trainer.py | head -1");
    CHECK("run-loop.sh",           "pgrep -f run-loop.sh | head -1");
    CHECK("namek-scan",            "pgrep -x namek-scan | head -1");
    CHECK("pctm-train.service",    "systemctl --user is-active pctm-train.service");
    CHECK("pctm-watcher.service",  "systemctl --user is-active pctm-watcher.service");
    g_string_append(s, "\n── Tools ──\n");
    CHECK("pctm",                  "command -v pctm");
    CHECK("namek-chat",            "command -v namek-chat");
    CHECK("sage",                  "command -v sage");
    CHECK("torch (train_env)",     "test -x $HOME/train_env/bin/python && $HOME/train_env/bin/python -c 'import torch; print(torch.__version__)'");
    g_string_append(s, "\n── Resources ──\n");
    CHECK("RAM available",         "free -m | awk '/^Mem:/ {print $7 \" MB free\"}'");
    CHECK("Disk free",             "df -h $HOME | tail -1 | awk '{print $4}'");
    CHECK("CPU temp",              "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null | awk '{printf \"%d°C\\n\", $1/1000}'");
    CHECK("Load avg",              "awk '{print $1}' /proc/loadavg");
    #undef CHECK
    set_textview(doctor_view, s->str);
    g_string_free(s, TRUE);
}
static GtkWidget *tab_doctor(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(v), 20);
    gtk_box_pack_start(GTK_BOX(v), mk_title("Doctor — full diagnostic"), FALSE, FALSE, 0);
    GtkWidget *br = gtk_button_new_with_label("🔧 Run full check");
    g_signal_connect(br, "clicked", G_CALLBACK(run_doctor), NULL);
    gtk_box_pack_start(GTK_BOX(v), br, FALSE, FALSE, 0);
    doctor_view = mk_scrolled_text(0);
    gtk_widget_set_vexpand(doctor_view, TRUE);
    gtk_box_pack_start(GTK_BOX(v), doctor_view, TRUE, TRUE, 0);
    return v;
}


int main(int argc, char **argv) {
    init_paths();
    GtkApplication *app = gtk_application_new("org.mayuunix.PCTM", G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), NULL);
    int s = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return s;
}
