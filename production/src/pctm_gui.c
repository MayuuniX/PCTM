/* pctm_gui.c — NAMEK GUI v2.0 — all tabs wired to real files/commands
 * Licence: MayuuniX Open Licence v1.0
 * Copyright (c) 2026 Mayuuej
 */
#include <gtk/gtk.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <time.h>

#define WIN_W 1180
#define WIN_H 760

static char scan_path[1024] = "namek-scan";
static char data_dir[1024];
static GtkWidget *status_label = NULL;
static GtkWidget *notebook = NULL;
static GtkCssProvider *g_css = NULL;
static const char *g_theme = "mayuunix";

static const char *THEME_MAYUUNIX =
"window{background-color:#141414;color:#f5f0e8;}"
"label{color:#f5f0e8;}"
"button{background-image:none;background-color:#1c1c22;color:#f5f0e8;border:1px solid #404044;border-radius:4px;padding:6px 12px;min-height:24px;}"
"button:hover{background-color:#2D6A4F;border-color:#F9A825;}"
"notebook{background-color:#141414;}"
"notebook tab{background-color:#1c1c22;color:#f5f0e8;padding:8px 14px;}"
"notebook tab:checked{background-color:#1A3C34;color:#F9A825;}"
"textview{background-color:#1c1c22;color:#f5f0e8;font-family:monospace;font-size:10pt;}"
".dim{color:#707070;}.ok{color:#40d060;}.bad{color:#e05050;}.head{color:#F9A825;font-weight:bold;}";

static const char *THEME_MIDNIGHT =
"window{background-color:#0d1117;color:#c9d1d9;}"
"label{color:#c9d1d9;}"
"button{background-image:none;background-color:#21262d;color:#58a6ff;border:1px solid #30363d;border-radius:4px;padding:6px 12px;min-height:24px;}"
"button:hover{background-color:#30475a;border-color:#58a6ff;}"
"notebook{background-color:#0d1117;}"
"notebook tab{background-color:#161b22;color:#c9d1d9;padding:8px 14px;}"
"notebook tab:checked{background-color:#21262d;color:#58a6ff;}"
"textview{background-color:#161b22;color:#c9d1d9;font-family:monospace;font-size:10pt;}"
".dim{color:#8b949e;}.ok{color:#3fb950;}.bad{color:#f85149;}.head{color:#58a6ff;font-weight:bold;}";

static const char *THEME_LIGHT =
"window{background-color:#f5f0e8;color:#141414;}"
"label{color:#141414;}"
"button{background-image:none;background-color:#e5e0d8;color:#141414;border:1px solid #a09080;border-radius:4px;padding:6px 12px;min-height:24px;}"
"button:hover{background-color:#d5d0c8;border-color:#c08000;}"
"notebook{background-color:#f5f0e8;}"
"notebook tab{background-color:#e5e0d8;color:#141414;padding:8px 14px;}"
"notebook tab:checked{background-color:#c0a080;color:#141414;}"
"textview{background-color:#ffffff;color:#141414;font-family:monospace;font-size:10pt;}"
".dim{color:#806050;}.ok{color:#206030;}.bad{color:#a04040;}.head{color:#c08000;font-weight:bold;}";

static const char *THEME_HIGH_CONTRAST =
"window{background-color:#000000;color:#ffffff;}"
"label{color:#ffffff;}"
"button{background-image:none;background-color:#000000;color:#ffffff;border:2px solid #ffffff;padding:6px 12px;min-height:24px;}"
"button:hover{background-color:#ffffff;color:#000000;}"
"notebook{background-color:#000000;}"
"notebook tab{background-color:#000000;color:#ffffff;padding:8px 14px;}"
"notebook tab:checked{background-color:#ffffff;color:#000000;}"
"textview{background-color:#000000;color:#ffffff;font-family:monospace;font-size:11pt;}"
".dim{color:#cccccc;}.ok{color:#60ff60;}.bad{color:#ff6060;}.head{color:#ffff00;font-weight:bold;}";

static void apply_theme(const char *name) {
    const char *css = THEME_MAYUUNIX;
    if (!strcmp(name, "midnight")) css = THEME_MIDNIGHT;
    else if (!strcmp(name, "light")) css = THEME_LIGHT;
    else if (!strcmp(name, "highcontrast")) css = THEME_HIGH_CONTRAST;
    if (!g_css) g_css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(g_css, css, -1, NULL);
    gtk_style_context_add_provider_for_screen(gdk_screen_get_default(),
        GTK_STYLE_PROVIDER(g_css), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_theme = name;
}

/* ===== helpers ===== */


static char *run_shell(const char *cmd) {
    FILE *p = popen(cmd, "r");
    if (!p) return g_strdup("");
    char *out = malloc(65536);
    size_t n = fread(out, 1, 65535, p);
    out[n] = 0;
    pclose(p);
    return out;
}
static char *run_cmd(const char *args) {
    char cmd[4096];
    snprintf(cmd, sizeof cmd, "'%s' %s 2>&1", scan_path, args);
    return run_shell(cmd);
}

static char *read_file(const char *path, long max) {
    FILE *f = fopen(path, "r");
    if (!f) return g_strdup("(file missing)\n");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz > max) { fseek(f, sz - max, SEEK_SET); }
    char *buf = malloc(max + 1);
    size_t n = fread(buf, 1, max, f);
    buf[n] = 0;
    fclose(f);
    return buf;
}

static char *read_ckpt(void) {
    char p[1200];
    snprintf(p, sizeof p, "%s/train.ckpt", data_dir);
    return read_file(p, 4096);
}

static char *tail_log(void) {
    return read_file("/var/log/namek.log", 32768);
}

/* query the pctm SQLite for models — returns table-formatted text */
static char *list_models(void) {
    char p[1200];
    snprintf(p, sizeof p, "%s/database/training.db", data_dir);
    gchar *cmd = g_strdup_printf(
        "sqlite3 '%s' 'SELECT id,name,kind,precision,trainable,compat,path FROM models ORDER BY id' 2>&1",
        p);
    gchar *out = NULL;
    g_spawn_command_line_sync(cmd, &out, NULL, NULL, NULL);
    g_free(cmd);
    if (!out || !*out) {
        g_free(out);
        return g_strdup("(no models registered — use pctm model add)\n");
    }
    return out;
}

static char *list_shards_summary(void) {
    char p[1200];
    snprintf(p, sizeof p, "%s/database/training.db", data_dir);
    gchar *cmd = g_strdup_printf(
        "sqlite3 -column -header '%s' "
        "\"SELECT rank, status, count(*) AS n, sum(bytes)/1048576 AS mb FROM shards GROUP BY rank,status ORDER BY rank,status\" 2>&1",
        p);
    gchar *out = NULL;
    g_spawn_command_line_sync(cmd, &out, NULL, NULL, NULL);
    g_free(cmd);
    return out ? out : g_strdup("(no data)\n");
}

/* write a training control file (pause/resume/stop) */
static void write_ctl(const char *name) {
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", data_dir, name);
    FILE *f = fopen(p, "w");
    if (f) { fprintf(f, "1\n"); fclose(f); }
}

static void remove_ctl(const char *name) {
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", data_dir, name);
    unlink(p);
}

static int file_exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0;
}

/* read a config key's value */
static char *conf_get(const char *file, const char *key) {
    char p[1200];
    snprintf(p, sizeof p, "%s/config/%s", data_dir, file);
    FILE *f = fopen(p, "r");
    if (!f) return g_strdup("");
    char line[1024];
    char *ret = g_strdup("");
    size_t kl = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, key, kl) && line[kl] == '=') {
            char *v = line + kl + 1;
            v[strcspn(v, "\n")] = 0;
            g_free(ret); ret = g_strdup(v);
            break;
        }
    }
    fclose(f);
    return ret;
}

/* ===== UI helpers ===== */

static void on_click(GtkButton *b, gpointer d) {
    (void)d;
    const char *cmd = g_object_get_data(G_OBJECT(b), "cmd");
    if (!cmd || !*cmd) {
        gtk_label_set_text(GTK_LABEL(status_label),
            "not wired — action pending");
        return;
    }
    char *out = run_cmd(cmd);
    if (status_label) {
        char *first = out ? strtok(out, "\n") : NULL;
        gtk_label_set_text(GTK_LABEL(status_label), first ? first : "done");
    }
    g_free(out);
}

static GtkWidget *btn(const char *label, const char *cmd) {
    GtkWidget *b = gtk_button_new_with_label(label);
    g_object_set_data_full(G_OBJECT(b), "cmd", g_strdup(cmd), g_free);
    g_signal_connect(b, "clicked", G_CALLBACK(on_click), NULL);
    return b;
}

static void on_custom(GtkButton *b, gpointer fp) {
    (void)b;
    void (*fn)(void) = (void (*)(void))fp;
    fn();
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "action complete");
}

static GtkWidget *btn_fn(const char *label, void (*fn)(void)) {
    GtkWidget *b = gtk_button_new_with_label(label);
    g_signal_connect(b, "clicked", G_CALLBACK(on_custom), (gpointer)fn);
    return b;
}

static GtkWidget *mktext(void) {
    GtkWidget *tv = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(tv), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    gtk_scrolled_window_set_min_content_height(GTK_SCROLLED_WINDOW(sw), 200);
    gtk_container_add(GTK_CONTAINER(sw), tv);
    return sw;
}

static GtkWidget *make_page(const char *title) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 16);
    gtk_widget_set_margin_end(v, 16);
    gtk_widget_set_margin_top(v, 12);
    gtk_widget_set_margin_bottom(v, 12);
    GtkWidget *h = gtk_label_new(NULL);
    char *m = g_markup_printf_escaped(
        "<span size='x-large' weight='bold'>%s</span>", title);
    gtk_label_set_markup(GTK_LABEL(h), m);
    g_free(m);
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);
    return v;
}

static void set_text(GtkWidget *sw, const char *txt) {
    GtkWidget *tv = gtk_bin_get_child(GTK_BIN(sw));
    if (!tv) return;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    gtk_text_buffer_set_text(buf, txt ? txt : "", -1);
}

/* ===== Dashboard ===== */
static GtkWidget *g_dash_status, *g_dash_ckpt, *g_dash_log;

static void dash_refresh_fast(void) {
    /* ckpt + log only — no subprocess, ~5ms */
    char *ck = read_ckpt(); set_text(g_dash_ckpt, ck); g_free(ck);
    char *lg = tail_log();
    char *last = lg;
    if (strlen(lg) > 2000) last = lg + strlen(lg) - 2000;
    set_text(g_dash_log, last);
    g_free(lg);
}

static void dash_refresh(void) {
    /* full refresh — runs `pctm status` (~1-2s), button-only */
    char *st = run_cmd("status");
    set_text(g_dash_status, st); g_free(st);
    dash_refresh_fast();
}

static void dash_pause(void)  { write_ctl("pause");  dash_refresh(); }
static void dash_resume(void) { remove_ctl("pause"); dash_refresh(); }
static void dash_stop(void)   { write_ctl("stop"); g_spawn_command_line_sync(
                                  "pkill -f namek-train", NULL, NULL, NULL, NULL); }

static GtkWidget *tab_dashboard(void) {
    GtkWidget *v = make_page("Dashboard");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", dash_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Pause",   dash_pause),   FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Resume",  dash_resume),  FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Stop",    dash_stop),    FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *l1 = gtk_label_new("Corpus status (pctm):");
    gtk_widget_set_halign(l1, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l1, FALSE, FALSE, 0);
    g_dash_status = mktext(); gtk_widget_set_size_request(g_dash_status, -1, 140);
    gtk_box_pack_start(GTK_BOX(v), g_dash_status, FALSE, FALSE, 0);
    GtkWidget *l2 = gtk_label_new("Training position (train.ckpt):");
    gtk_widget_set_halign(l2, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l2, FALSE, FALSE, 0);
    g_dash_ckpt = mktext(); gtk_widget_set_size_request(g_dash_ckpt, -1, 70);
    gtk_box_pack_start(GTK_BOX(v), g_dash_ckpt, FALSE, FALSE, 0);
    GtkWidget *l3 = gtk_label_new("Training log (last 2KB):");
    gtk_widget_set_halign(l3, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l3, FALSE, FALSE, 0);
    g_dash_log = mktext(); gtk_widget_set_vexpand(g_dash_log, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_dash_log, TRUE, TRUE, 0);
    return v;
}

/* ===== Corpus ===== */
static GtkWidget *g_corpus_sum, *g_corpus_scan;

static void corpus_refresh(void) {
    char *s = list_shards_summary();
    set_text(g_corpus_sum, s); g_free(s);
    char *st = run_cmd("status");
    char *last = st;
    if (strlen(st) > 500) last = st + strlen(st) - 500;
    set_text(g_corpus_scan, last);
    g_free(st);
}

static void corpus_do_scan(void) {
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "scanning...");
    char *out = run_cmd("scan");
    if (status_label) {
        char *last = out;
        if (out && strlen(out) > 4000) last = out + strlen(out) - 4000;
        gtk_label_set_text(GTK_LABEL(status_label), last ? "scan done" : "scan failed");
    }
    g_free(out);
    corpus_refresh();
}

static void corpus_gc(void) {
    char *out = run_cmd("gc");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), out ? strtok(out,"\n") : "gc done");
    g_free(out);
    corpus_refresh();
}

static void corpus_retry(void) {
    char *out = run_cmd("retry");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), out ? strtok(out,"\n") : "retry done");
    g_free(out);
    corpus_refresh();
}

static GtkWidget *tab_corpus(void) {
    GtkWidget *v = make_page("Corpus");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", corpus_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Scan now", corpus_do_scan), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Retry failed", corpus_retry), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("GC stale", corpus_gc), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *l1 = gtk_label_new("Shards by rank+status:");
    gtk_widget_set_halign(l1, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l1, FALSE, FALSE, 0);
    g_corpus_sum = mktext(); gtk_widget_set_vexpand(g_corpus_sum, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_corpus_sum, TRUE, TRUE, 0);
    GtkWidget *l2 = gtk_label_new("Last scan output:");
    gtk_widget_set_halign(l2, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l2, FALSE, FALSE, 0);
    g_corpus_scan = mktext(); gtk_widget_set_size_request(g_corpus_scan, -1, 160);
    gtk_box_pack_start(GTK_BOX(v), g_corpus_scan, FALSE, FALSE, 0);
    return v;
}

/* ===== Models ===== */
static GtkWidget *g_models_text;

static void models_refresh(void) {
    char *m = list_models();
    set_text(g_models_text, m); g_free(m);
}

static void models_discover_clicked(GtkButton *b, gpointer d) {
    (void)d;
    GtkWidget *fc = gtk_file_chooser_dialog_new(
        "Pick model directory", GTK_WINDOW(gtk_widget_get_toplevel(GTK_WIDGET(b))),
        GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER,
        "Cancel", GTK_RESPONSE_CANCEL, "Select", GTK_RESPONSE_ACCEPT, NULL);
    if (gtk_dialog_run(GTK_DIALOG(fc)) == GTK_RESPONSE_ACCEPT) {
        char *dir = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(fc));
        char cmd[2048];
        snprintf(cmd, sizeof cmd, "model discover '%s'", dir);
        char *out = run_cmd(cmd);
        if (status_label) {
            char *first = out ? strtok(out, "\n") : NULL;
            gtk_label_set_text(GTK_LABEL(status_label), first ? first : "discovered");
        }
        g_free(out);
        g_free(dir);
        models_refresh();
    }
    gtk_widget_destroy(fc);
}

static void models_use_clicked(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    GtkWidget *dlg = gtk_dialog_new_with_buttons("Select model ID", NULL,
        GTK_DIALOG_MODAL, "_OK", GTK_RESPONSE_OK, "_Cancel", GTK_RESPONSE_CANCEL, NULL);
    GtkWidget *entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(entry), "model id (number)");
    gtk_container_add(GTK_CONTAINER(gtk_dialog_get_content_area(GTK_DIALOG(dlg))), entry);
    gtk_widget_show_all(dlg);
    if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_OK) {
        const char *t = gtk_entry_get_text(GTK_ENTRY(entry));
        if (t && *t) {
            char cmd[256]; snprintf(cmd, sizeof cmd, "model use %s", t);
            char *out = run_cmd(cmd);
            if (status_label) {
                char *first = out ? strtok(out, "\n") : NULL;
                gtk_label_set_text(GTK_LABEL(status_label), first ? first : "selected");
            }
            g_free(out);
            models_refresh();
        }
    }
    gtk_widget_destroy(dlg);
}

static GtkWidget *tab_models(void) {
    GtkWidget *v = make_page("Models");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", models_refresh), FALSE, FALSE, 0);
    GtkWidget *bdis = gtk_button_new_with_label("Discover…");
    g_signal_connect(bdis, "clicked", G_CALLBACK(models_discover_clicked), NULL);
    gtk_box_pack_start(GTK_BOX(r), bdis, FALSE, FALSE, 0);
    GtkWidget *buse = gtk_button_new_with_label("Use model id…");
    g_signal_connect(buse, "clicked", G_CALLBACK(models_use_clicked), NULL);
    gtk_box_pack_start(GTK_BOX(r), buse, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_models_text = mktext(); gtk_widget_set_vexpand(g_models_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_models_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Training ===== */
static GtkWidget *g_tr_ckpt, *g_tr_log;

static void tr_refresh(void) {
    char *ck = read_ckpt(); set_text(g_tr_ckpt, ck); g_free(ck);
    char *lg = tail_log();
    char *last = lg;
    if (strlen(lg) > 4000) last = lg + strlen(lg) - 4000;
    set_text(g_tr_log, last);
    g_free(lg);
}

static void tr_pause(void)  { write_ctl("pause");  tr_refresh(); }
static void tr_resume(void) { remove_ctl("pause"); tr_refresh(); }
static void tr_stop(void)   {
    write_ctl("stop");
    (void)!system("pkill -f namek-train");
    tr_refresh();
}
static void tr_start(void)  {
    remove_ctl("pause"); remove_ctl("stop");
    (void)!system("setsid /usr/bin/namek run >/dev/null 2>&1 &");
}

static GtkWidget *tab_training(void) {
    GtkWidget *v = make_page("Training");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", tr_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Start now", tr_start), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Pause", tr_pause), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Resume", tr_resume), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Stop + kill", tr_stop), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *l1 = gtk_label_new("train.ckpt (shard + step position):");
    gtk_widget_set_halign(l1, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l1, FALSE, FALSE, 0);
    g_tr_ckpt = mktext(); gtk_widget_set_size_request(g_tr_ckpt, -1, 80);
    gtk_box_pack_start(GTK_BOX(v), g_tr_ckpt, FALSE, FALSE, 0);
    GtkWidget *l2 = gtk_label_new("Training log (last 4KB):");
    gtk_widget_set_halign(l2, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l2, FALSE, FALSE, 0);
    g_tr_log = mktext(); gtk_widget_set_vexpand(g_tr_log, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_tr_log, TRUE, TRUE, 0);
    return v;
}

/* ===== Scheduler (file-based control) ===== */
static GtkWidget *g_sched_state;

static void sched_refresh(void) {
    char p[1200], buf[4096]; size_t w = 0; buf[0] = 0;
    w += snprintf(buf + w, sizeof buf - w, "Control files:\n");
    snprintf(p, sizeof p, "%s/pause", data_dir);
    w += snprintf(buf + w, sizeof buf - w, "  pause: %s\n",
        file_exists(p) ? "EXISTS (training paused)" : "(not set)");
    snprintf(p, sizeof p, "%s/stop", data_dir);
    w += snprintf(buf + w, sizeof buf - w, "  stop:  %s\n",
        file_exists(p) ? "EXISTS (training blocked)" : "(not set)");
    snprintf(p, sizeof p, "%s/train.ckpt", data_dir);
    struct stat st;
    if (stat(p, &st) == 0) {
        char ts[64]; struct tm t; localtime_r(&st.st_mtime, &t);
        strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &t);
        w += snprintf(buf + w, sizeof buf - w,
            "\n  ckpt mtime: %s\n  ckpt size:  %ld bytes\n",
            ts, (long)st.st_size);
    }
    gchar *idle = NULL;
    idle = run_shell("xprintidle");
    if (idle && *idle) {
        long ms = atol(idle);
        w += snprintf(buf + w, sizeof buf - w,
            "\n  xprintidle: %ld ms (%ld min)\n", ms, ms/60000);
        w += snprintf(buf + w, sizeof buf - w, "  idle gate: %s\n",
            ms >= 1800000 ? "OPEN (>=30 min, training will run)"
                          : "CLOSED (<30 min, training skipped)");
    }
    g_free(idle);
    set_text(g_sched_state, buf);
}

static void sched_set_pause(void)  { write_ctl("pause");  sched_refresh(); }
static void sched_set_resume(void) { remove_ctl("pause"); remove_ctl("stop"); sched_refresh(); }
static void sched_set_stop(void)   { write_ctl("stop");   sched_refresh(); }

static GtkWidget *tab_scheduler(void) {
    GtkWidget *v = make_page("Scheduler");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", sched_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Pause", sched_set_pause), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Resume", sched_set_resume), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Stop", sched_set_stop), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_sched_state = mktext(); gtk_widget_set_vexpand(g_sched_state, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_sched_state, TRUE, TRUE, 0);
    return v;
}

/* ===== Recovery ===== */
static GtkWidget *g_rec_text;

static void rec_refresh(void) {
    char p[1200], buf[8192]; size_t w = 0; buf[0] = 0;
    snprintf(p, sizeof p, "%s/train.ckpt", data_dir);
    w += snprintf(buf + w, sizeof buf - w, "=== train.ckpt ===\n");
    FILE *f = fopen(p, "r");
    if (f) {
        size_t n = fread(buf + w, 1, sizeof buf - w - 1, f);
        w += n; buf[w] = 0; fclose(f);
    } else {
        w += snprintf(buf + w, sizeof buf - w,
            "(no checkpoint - will start from shard 0)\n");
    }
    w += snprintf(buf + w, sizeof buf - w, "\n=== checkpoints/ dir ===\n");
    snprintf(p, sizeof p, "%s/checkpoints", data_dir);
    gchar *ls = NULL;
    gchar *cmd = g_strdup_printf("ls -la '%s' 2>&1", p);
    g_spawn_command_line_sync(cmd, &ls, NULL, NULL, NULL);
    g_free(cmd);
    if (ls) { w += snprintf(buf + w, sizeof buf - w, "%s", ls); g_free(ls); }
    set_text(g_rec_text, buf);
}

static void rec_reset(void) {
    GtkWidget *dlg = gtk_message_dialog_new(NULL, GTK_DIALOG_MODAL,
        GTK_MESSAGE_QUESTION, GTK_BUTTONS_YES_NO,
        "Reset training checkpoint?\n\nStarts from shard 0 on next run.");
    if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_YES) {
        char p[1200];
        snprintf(p, sizeof p, "%s/train.ckpt", data_dir);
        unlink(p);
        if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "checkpoint reset");
    }
    gtk_widget_destroy(dlg);
    rec_refresh();
}

static GtkWidget *tab_recovery(void) {
    GtkWidget *v = make_page("Recovery");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", rec_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Reset checkpoint", rec_reset), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_rec_text = mktext(); gtk_widget_set_vexpand(g_rec_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_rec_text, TRUE, TRUE, 0);
    return v;
}

/* ===== History ===== */
static GtkWidget *g_hist_text;

static void hist_refresh(void) {
    char p[1200], buf[16384]; size_t w = 0; buf[0] = 0;
    w += snprintf(buf + w, sizeof buf - w, "=== state_log (pctm DB) ===\n");
    snprintf(p, sizeof p, "%s/database/training.db", data_dir);
    gchar *cmd = g_strdup_printf(
        "sqlite3 -column -header '%s' "
        "\"SELECT datetime(ts,'unixepoch','localtime') as time, from_state, to_state, note "
        "FROM state_log ORDER BY id DESC LIMIT 30\" 2>&1", p);
    gchar *out = NULL;
    g_spawn_command_line_sync(cmd, &out, NULL, NULL, NULL);
    g_free(cmd);
    if (out) { w += snprintf(buf + w, sizeof buf - w, "%s\n", out); g_free(out); }
    w += snprintf(buf + w, sizeof buf - w, "\n=== training log losses (last 20) ===\n");
    FILE *f = fopen("/var/log/namek.log", "r");
    if (f) {
        char line[512];
        char *lines[20] = {0}; int n = 0;
        while (fgets(line, sizeof line, f)) {
            if (strstr(line, "loss")) {
                if (lines[n % 20]) free(lines[n % 20]);
                lines[n % 20] = strdup(line);
                n++;
            }
        }
        fclose(f);
        for (int i = 0; i < 20 && i < n; i++) {
            char *ln = lines[(n - (i < n ? i : 0) - 1 + 20*20) % 20];
            if (ln) { w += snprintf(buf + w, sizeof buf - w, "%s", ln); free(ln); }
            if (w > sizeof buf - 512) break;
        }
    } else {
        w += snprintf(buf + w, sizeof buf - w,
            "(no log yet — training hasn't run)\n");
    }
    set_text(g_hist_text, buf);
}

static GtkWidget *tab_history(void) {
    GtkWidget *v = make_page("History");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", hist_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_hist_text = mktext(); gtk_widget_set_vexpand(g_hist_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_hist_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Throughput ===== */
static GtkWidget *g_thr_text;

static void thr_refresh(void) {
    char buf[8192]; size_t w = 0; buf[0] = 0;
    w += snprintf(buf + w, sizeof buf - w,
        "=== training throughput (from /var/log/namek.log) ===\n\n");
    FILE *f = fopen("/var/log/namek.log", "r");
    if (!f) {
        w += snprintf(buf + w, sizeof buf - w,
            "No log. Training has not run yet.\n"
            "Start it: namek-train --shards ... --ckpt ... & \n"
            "Or wait for cron tick at idle.\n");
    } else {
        char line[512];
        double losses[100]; long steps[100]; int n = 0;
        time_t first_t = 0, last_t = 0;
        while (fgets(line, sizeof line, f)) {
            char *sp = strstr(line, "step ");
            char *lp = strstr(line, "loss ");
            if (sp && lp && n < 100) {
                long step = atol(sp + 5);
                double loss = atof(lp + 5);
                steps[n] = step; losses[n] = loss; n++;
                if (n == 1) first_t = time(NULL);
                last_t = time(NULL);
            }
        }
        fclose(f);
        if (n < 2) {
            w += snprintf(buf + w, sizeof buf - w,
                "Fewer than 2 loss lines in log. Cannot compute stats.\n");
        } else {
            double first_loss = losses[0], last_loss = losses[n-1];
            double best = first_loss;
            for (int i = 1; i < n; i++) if (losses[i] < best) best = losses[i];
            w += snprintf(buf + w, sizeof buf - w,
                "Samples in log: %d\n"
                "First loss:    %.4f (step %ld)\n"
                "Last loss:     %.4f (step %ld)\n"
                "Best loss:     %.4f\n"
                "Delta:         %+.4f\n\n"
                "Loss per step: %.6f\n",
                n, first_loss, steps[0], last_loss, steps[n-1],
                best, last_loss - first_loss,
                (last_loss - first_loss) / (steps[n-1] - steps[0] + 1));
        }
    }
    w += snprintf(buf + w, sizeof buf - w,
        "\n=== measured plan ladder (v3.3 blueprint) ===\n"
        ">=100 tok/s   Full      50,000 triples  ~35h\n"
        "50-100        Standard   5,000 triples  ~7h\n"
        "10-50         Reduced    5,000 triples  ~30h\n"
        "<10           Unsuitable — current run qualifies\n\n"
        "Current: ~7 sec/step, 100 steps/shard = 12 min/shard.\n"
        "20,000 shards = ~166 days continuous.\n"
        "At 8h/night idle = ~500 days per full pass.\n");
    set_text(g_thr_text, buf);
}

static GtkWidget *tab_throughput(void) {
    GtkWidget *v = make_page("Throughput");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", thr_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_thr_text = mktext(); gtk_widget_set_vexpand(g_thr_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_thr_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Routing ===== */
static GtkWidget *g_rout_text;

static void rout_refresh(void) {
    char buf[4096];
    snprintf(buf, sizeof buf,
        "=== inference routing ===\n\n"
        "Not implemented yet.\n\n"
        "The routing layer would do:\n"
        "  PC question  -> FTS5 search pc_index, format evidence\n"
        "  General task -> run trained LoRA on SmolLM2, verify output\n"
        "  /net URL     -> fetch, add to corpus, mark needs_retrain\n\n"
        "Currently there is no inference binary.\n"
        "Only the trainer (namek-train) exists.\n"
        "namek-train writes LoRA adapters (MXLORA format) to output path.\n"
        "No consumer for the adapter yet.\n\n"
        "=== routing audit (empty) ===\n"
        "(no inference = no audit rows)\n");
    set_text(g_rout_text, buf);
}

static GtkWidget *tab_routing(void) {
    GtkWidget *v = make_page("Routing");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", rout_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_rout_text = mktext(); gtk_widget_set_vexpand(g_rout_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_rout_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Settings ===== */
static GtkWidget *g_set_edit;
static void set_refresh(void) {
    char p[1200], buf[8192]; size_t w = 0; buf[0] = 0;
    snprintf(p, sizeof p, "%s/config/training.conf", data_dir);
    w += snprintf(buf + w, sizeof buf - w, "=== training.conf ===\n");
    FILE *f = fopen(p, "r");
    if (f) { size_t n = fread(buf + w, 1, sizeof buf - w - 512, f); w += n; buf[w] = 0; fclose(f); }
    else w += snprintf(buf + w, sizeof buf - w, "(missing)\n");
    snprintf(p, sizeof p, "%s/config/scheduler.conf", data_dir);
    w += snprintf(buf + w, sizeof buf - w, "\n=== scheduler.conf ===\n");
    f = fopen(p, "r");
    if (f) { size_t n = fread(buf + w, 1, sizeof buf - w - 1, f); w += n; buf[w] = 0; fclose(f); }
    else w += snprintf(buf + w, sizeof buf - w, "(missing)\n");
    GtkWidget *tv = gtk_bin_get_child(GTK_BIN(g_set_edit));
    if (tv) gtk_text_buffer_set_text(gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv)), buf, -1);
}
static void set_open_editor(void) {
    g_spawn_command_line_sync(
        "x-terminal-emulator -e sh -c 'nano ~/.local/share/pc-truth-training/config/training.conf; read' &",
        NULL, NULL, NULL, NULL);
}
static GtkWidget *tab_settings(void) {
    GtkWidget *v = make_page("Settings");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", set_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Edit training.conf", set_open_editor), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *l = gtk_label_new("Config at ~/.local/share/pc-truth-training/config/. Changes apply to next run.");
    gtk_label_set_line_wrap(GTK_LABEL(l), TRUE);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l, FALSE, FALSE, 0);
    g_set_edit = mktext(); gtk_widget_set_vexpand(g_set_edit, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_set_edit, TRUE, TRUE, 0);
    return v;
}

/* ===== Themes ===== */
static void theme_clicked(GtkButton *b, gpointer d) {
    (void)d;
    const char *name = g_object_get_data(G_OBJECT(b), "theme");
    if (!name) return;
    apply_theme(name);
    char *msg = g_strdup_printf("theme: %s", name);
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), msg);
    g_free(msg);
}
static GtkWidget *theme_btn(const char *label, const char *key) {
    GtkWidget *b = gtk_button_new_with_label(label);
    g_object_set_data_full(G_OBJECT(b), "theme", g_strdup(key), g_free);
    g_signal_connect(b, "clicked", G_CALLBACK(theme_clicked), NULL);
    return b;
}
static GtkWidget *tab_themes(void) {
    GtkWidget *v = make_page("Themes");
    const char *names[] = {"MayuuniX (default)", "Midnight", "Light", "High Contrast", NULL};
    const char *keys[]  = {"mayuunix", "midnight", "light", "highcontrast", NULL};
    for (int i = 0; names[i]; i++) {
        GtkWidget *b = theme_btn(names[i], keys[i]);
        gtk_widget_set_size_request(b, 240, 40);
        gtk_box_pack_start(GTK_BOX(v), b, FALSE, FALSE, 0);
    }
    GtkWidget *l = gtk_label_new("Theme applies immediately.");
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l, FALSE, FALSE, 0);
    return v;
}

/* ===== Permissions ===== */
static GtkWidget *g_perm_text;
static void perm_check(const char *label, const char *path, int want_w, int want_x,
                       char *buf, size_t bufsz, size_t *w) {
    struct stat st;
    if (stat(path, &st) != 0) { *w += snprintf(buf + *w, bufsz - *w, "  [MISSING] %-14s %s\n", label, path); return; }
    const char *okr = access(path, R_OK) == 0 ? "r" : "-";
    const char *okw = access(path, W_OK) == 0 ? "w" : "-";
    const char *okx = access(path, X_OK) == 0 ? "x" : "-";
    int ok = 1;
    if (want_w && okw[0] == '-') ok = 0;
    if (want_x && okx[0] == '-') ok = 0;
    *w += snprintf(buf + *w, bufsz - *w, "  [%s] %-14s %s (%s%s%s)\n",
        ok ? " OK " : "FAIL", label, path, okr, okw, okx);
}
static void perm_refresh(void) {
    char buf[8192]; size_t w = 0; buf[0] = 0;
    w += snprintf(buf + w, sizeof buf - w, "=== file permissions ===\n");
    perm_check("data dir", data_dir, 1, 1, buf, sizeof buf, &w);
    char p[1200];
    snprintf(p, sizeof p, "%s/shards/gold", data_dir); perm_check("shards/gold", p, 0, 0, buf, sizeof buf, &w);
    snprintf(p, sizeof p, "%s/train.ckpt", data_dir); perm_check("train.ckpt", p, 1, 0, buf, sizeof buf, &w);
    perm_check("namek.log", "/var/log/namek.log", 1, 0, buf, sizeof buf, &w);
    perm_check("namek-train", "/usr/bin/namek-train", 0, 1, buf, sizeof buf, &w);
    perm_check("namek-scan", "/usr/bin/namek-scan", 0, 1, buf, sizeof buf, &w);
    perm_check("model", "/home/mayuu/Downloads/model.safetensors", 0, 0, buf, sizeof buf, &w);
    perm_check("vocab", "/home/mayuu/Downloads/vocab.json", 0, 0, buf, sizeof buf, &w);
    w += snprintf(buf + w, sizeof buf - w, "\n=== xprintidle ===\n");
    if (access("/usr/bin/xprintidle", X_OK) == 0)
        w += snprintf(buf + w, sizeof buf - w, "  [ OK ] installed\n");
    else
        w += snprintf(buf + w, sizeof buf - w, "  [FAIL] missing — sudo apt install xprintidle\n");
    w += snprintf(buf + w, sizeof buf - w, "\n=== DISPLAY ===\n");
    const char *disp = getenv("DISPLAY");
    w += snprintf(buf + w, sizeof buf - w, "  DISPLAY = %s\n", disp ? disp : "(unset)");
    set_text(g_perm_text, buf);
}
static GtkWidget *tab_permissions(void) {
    GtkWidget *v = make_page("Permissions");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Re-check", perm_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_perm_text = mktext(); gtk_widget_set_vexpand(g_perm_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_perm_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Logs ===== */
static GtkWidget *g_log_text;
static const char *g_log_path = "/var/log/namek.log";
static void log_refresh(void) {
    char *txt = read_file(g_log_path, 65536);
    char *last = txt;
    if (strlen(txt) > 8192) last = txt + strlen(txt) - 8192;
    set_text(g_log_text, last);
    g_free(txt);
}
static void log_clear(void) {
    FILE *f = fopen(g_log_path, "w");
    if (f) fclose(f);
    log_refresh();
}
static GtkWidget *tab_logs(void) {
    GtkWidget *v = make_page("Logs");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", log_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Clear log", log_clear), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *l = gtk_label_new("Source: /var/log/namek.log");
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l, FALSE, FALSE, 0);
    g_log_text = mktext(); gtk_widget_set_vexpand(g_log_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_log_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Runtime tab ===== */
static GtkWidget *g_rt_text;

static void rt_refresh(void) {
    char buf[8192]; size_t w = 0; buf[0] = 0;
    gchar *bk = NULL, *md = NULL, *det = NULL;
    bk = run_shell("/usr/bin/namek-backend-detect");
    if (bk) bk[strcspn(bk, "\n")] = 0;
    md = run_shell("namek-scan model list 2>/dev/null | tail -1");
    if (md) md[strcspn(md, "\n")] = 0;
    char *ck = read_ckpt();
    det = run_shell("/usr/bin/namek-rt-detect");
    w += snprintf(buf + w, sizeof buf - w,
        "=== active backend ===\n  %s\n\n"
        "=== current model (from pctm models table) ===\n  %s\n\n"
        "=== checkpoint position ===\n%s\n"
        "=== full runtime detection ===\n%s",
        (bk && *bk) ? bk : "unknown",
        (md && *md) ? md : "(none selected)",
        ck ? ck : "",
        det ? det : "");
    g_free(bk); g_free(md); g_free(ck); g_free(det);
    set_text(g_rt_text, buf);
}

static GtkWidget *tab_runtime(void) {
    GtkWidget *v = make_page("Runtime");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Refresh", rt_refresh), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_rt_text = mktext(); gtk_widget_set_vexpand(g_rt_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_rt_text, TRUE, TRUE, 0);
    return v;
}

/* ===== Doctor tab ===== */
static GtkWidget *g_doc_text;
static void doctor_run(void) {
    char buf[16384]; size_t w = 0; buf[0] = 0;
    int fail = 0, warn = 0, ok = 0;
    w += snprintf(buf+w,sizeof buf-w,"=== NAMEK Doctor ===\n\n--- binaries ---\n");
    #define CK(c,n,m) do { if(c){w+=snprintf(buf+w,sizeof buf-w,"  [ OK ] %s\n",n);ok++;} else {w+=snprintf(buf+w,sizeof buf-w,"  [FAIL] %s - %s\n",n,m);fail++;} } while(0)
    #define WK(c,n,m) do { if(c){w+=snprintf(buf+w,sizeof buf-w,"  [ OK ] %s\n",n);ok++;} else {w+=snprintf(buf+w,sizeof buf-w,"  [WARN] %s - %s\n",n,m);warn++;} } while(0)
    CK(access("/usr/bin/namek",X_OK)==0,"namek wrapper","missing");
    CK(access("/usr/bin/namek-train",X_OK)==0,"namek-train","missing");
    CK(access("/usr/bin/namek-scan",X_OK)==0,"namek-scan","missing");
    CK(access("/usr/bin/namek-gui",X_OK)==0,"namek-gui","missing");
    CK(access("/usr/bin/namek-discover",X_OK)==0,"namek-discover","missing");
    CK(access("/usr/bin/namek-chat",X_OK)==0,"namek-chat","missing");
    WK(access("/usr/bin/namek-backend-detect",X_OK)==0,"backend-detect","missing");
    WK(access("/usr/bin/namek-rt-detect",X_OK)==0,"rt-detect","missing");
    w += snprintf(buf+w,sizeof buf-w,"\n--- data ---\n");
    char p[1200];
    snprintf(p,sizeof p,"%s/shards/gold",data_dir);
    CK(access(p,R_OK)==0,"shards/gold","missing");
    snprintf(p,sizeof p,"%s/train.ckpt",data_dir);
    WK(access(p,F_OK)==0,"train.ckpt","no ckpt");
    CK(access("/var/log/namek.log",W_OK)==0,"namek.log writable","chown");
    w += snprintf(buf+w,sizeof buf-w,"\n--- model ---\n");
    CK(access("/home/mayuu/Downloads/model.safetensors",R_OK)==0,"SmolLM2 weights","missing");
    CK(access("/home/mayuu/Downloads/vocab.json",R_OK)==0,"vocab.json","missing");
    w += snprintf(buf+w,sizeof buf-w,"\n--- runtime ---\n");
    CK(access("/usr/bin/xprintidle",X_OK)==0,"xprintidle","missing");
    char *bk = run_shell("/usr/bin/namek-backend-detect 2>/dev/null");
    if (bk) bk[strcspn(bk,"\n")]=0;
    w += snprintf(buf+w,sizeof buf-w,"  [INFO] backend: %s\n",(bk&&*bk)?bk:"unknown");
    g_free(bk);
    w += snprintf(buf+w,sizeof buf-w,"\n--- schedule ---\n");
    CK(access("/etc/cron.d/namek",R_OK)==0,"cron.d/namek","missing");
    WK(access("/etc/xdg/autostart/namek.desktop",R_OK)==0,"autostart","missing");
    w += snprintf(buf+w,sizeof buf-w,"\n--- control ---\n");
    snprintf(p,sizeof p,"%s/pause",data_dir);
    w += snprintf(buf+w,sizeof buf-w,"  [INFO] pause: %s\n",access(p,F_OK)==0?"SET":"not set");
    snprintf(p,sizeof p,"%s/stop",data_dir);
    if (access(p,F_OK)==0) w += snprintf(buf+w,sizeof buf-w,"  [WARN] stop SET\n");
    else w += snprintf(buf+w,sizeof buf-w,"  [INFO] stop: not set\n");
    w += snprintf(buf+w,sizeof buf-w,"\n--- processes ---\n");
    char *ps = run_shell("pgrep -af 'namek-train|namek-gui|namek-backend' 2>/dev/null|head -5");
    if (ps&&*ps) w += snprintf(buf+w,sizeof buf-w,"%s",ps);
    else w += snprintf(buf+w,sizeof buf-w,"  (none running)\n");
    g_free(ps);
    w += snprintf(buf+w,sizeof buf-w,"\n=== %d OK, %d warnings, %d failures ===\n",ok,warn,fail);
    if (fail==0&&warn==0) w += snprintf(buf+w,sizeof buf-w,"SYSTEM HEALTHY\n");
    else if (fail==0) w += snprintf(buf+w,sizeof buf-w,"USABLE - warnings only\n");
    else w += snprintf(buf+w,sizeof buf-w,"ACTION NEEDED\n");
    set_text(g_doc_text, buf);
}
static GtkWidget *tab_doctor(void) {
    GtkWidget *v = make_page("Doctor");
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Run full check", doctor_run), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    g_doc_text = mktext(); gtk_widget_set_vexpand(g_doc_text, TRUE);
    gtk_box_pack_start(GTK_BOX(v), g_doc_text, TRUE, TRUE, 0);
    return v;
}

/* ===== About ===== */
static GtkWidget *tab_about(void) {
    GtkWidget *v = make_page("About");
    const char *txt =
        "NAMEK - PC-Truth LoRA Trainer for MayuuniX\n"
        "NAMEK = N-amek A-utonomous N-eural E-ngine K-ernel\n"
        "PCTM  = PC-Truth Manager (corpus+trainer framework NAMEK ships)\n"
        "Version 1.0.2 | MayuuniX Open Licence v1.0 | South Africa\n"
        "Created by Mayuuej (Mayuu) <mayuujay@gmail.com>\n\n"
        "=== BINARIES (this app runs on) ===\n"
        "  /usr/bin/namek                 CLI wrapper, backend dispatcher\n"
        "  /usr/bin/namek-gui             this GTK3 window\n"
        "  /usr/bin/namek-train           C LoRA trainer\n"
        "  /usr/bin/namek-scan            corpus scanner\n"
        "  /usr/bin/namek-discover        finds models + runtimes\n"
        "  /usr/bin/namek-chat            one-shot inference\n"
        "  /usr/bin/namek-backend-detect  auto-selects backend\n"
        "  /usr/bin/namek-rt-detect       CPU/GPU feature detection\n"
        "  /usr/bin/namek-backend-c-scalar.sh   ACTIVE on this machine\n"
        "  /usr/bin/namek-backend-llamafile.sh  dormant (needs AVX2+llama-finetune)\n"
        "  /usr/bin/namek-backend-pytorch.sh    dormant (needs GPU+torch+peft)\n\n"
        "=== EXTERNAL BINARIES CALLED ===\n"
        "  /usr/bin/xprintidle           idle detection (required)\n"
        "  /usr/bin/cron                 schedule trigger\n"
        "  /usr/bin/sqlite3              corpus queries\n"
        "  ~/GUFF/bin/llamafile-0.10.6   GGUF inference (Chat tab)\n"
        "  ~/train_env/bin/python        PyTorch backend (if GPU)\n\n"
        "=== BUILD DEPS (compile source) ===\n"
        "  gcc / tcc  libgtk-3-dev  libsqlite3-dev  libx11-dev\n\n"
        "=== RUNTIME DEPS (deb) ===\n"
        "  libc6 libsqlite3-0 libgtk-3-0 libx11-6 libxss1 xprintidle\n"
        "  Recommends: cron\n\n"
        "=== DATA ===\n"
        "  ~/.local/share/pc-truth-training/\n"
        "    config/training.conf    backend, roots, seq_len, lr\n"
        "    config/scheduler.conf   mode, windows, idle_minutes\n"
        "    shards/gold/*.txt       35,920 shards, 4.7 GB\n"
        "    database/training.db    SQLite corpus store\n"
        "    train.ckpt              shard=N off=B step=S\n"
        "    pause, stop             control flags\n"
        "  /var/log/namek.log        training log\n"
        "  /etc/cron.d/namek         @reboot + */10 * * * *\n\n"
        "=== FLOW ===\n"
        "  1. Scan corpus dirs -> 1MB SHA256 shards\n"
        "  2. Load SmolLM2-135M BF16 weights\n"
        "  3. Train LoRA r=8 (q_proj,v_proj) x 30 layers\n"
        "  4. Save MXLORA + train.ckpt every 10 steps\n"
        "  5. Only when xprintidle >= 30 min\n"
        "  6. Survives reboot (cron), power cut (ckpt), crash\n\n"
        "=== BACKEND AUTO-SELECT ===\n"
        "  pytorch-gpu  GPU+torch.cuda+peft     ~50-100x\n"
        "  llamafile    AVX2+llama-finetune     ~10-30x\n"
        "  c-scalar     else (this machine)     ~7 sec/step\n\n"
        "=== THIS MACHINE ===\n"
        "  CPU  Intel i3-380M @ 2.53GHz\n"
        "  SIMD sse4_2 only (no avx, avx2, fma, f16c)\n"
        "  GPU  AMD Mobility Radeon HD 5430/5450/5470 (2010)\n"
        "  GPU  NOT ROCm-compatible (needs gfx9+ 2017+)\n"
        "  Backend: c-scalar | precision FP32 scalar\n\n"
        "=== ETA ===\n"
        "  20,000 shards x 12 min = ~166 days continuous\n"
        "  At 8h/night idle       = ~500 days per pass\n\n"
        "=== LIMITS ===\n"
        "  - No inference over trained LoRA yet (adapters written)\n"
        "  - Catastrophic forgetting (no replay buffer)\n"
        "  - No cloud, no telemetry, no GPU on THIS machine\n\n"
        "MayuuniX Open Licence v1.0. South Africa. (c) 2026 Mayuuej.\n";
    GtkWidget *l = gtk_label_new(txt);
    gtk_label_set_selectable(GTK_LABEL(l), TRUE);
    gtk_label_set_line_wrap(GTK_LABEL(l), TRUE);
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_widget_set_valign(l, GTK_ALIGN_START);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    gtk_container_add(GTK_CONTAINER(sw), l);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    return v;
}


/* ===== Chat tab ===== */
static GtkWidget *g_chat_models, *g_chat_out, *g_chat_prompt;

static void chat_load_models(void) {
    char *list = run_shell("namek-discover 2>/dev/null");
    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(g_chat_models));
    char *save = NULL;
    char *line = strtok_r(list, "\n", &save);
    int n = 0;
    while (line) {
        char *fields[5] = {0};
        char *p = line;
        for (int i = 0; i < 4; i++) {
            char *t = strchr(p, '\t');
            if (!t) break;
            *t = 0; fields[i] = p; p = t + 1;
        }
        fields[4] = p;
        if (fields[0] && fields[1] && fields[2] && fields[3] && fields[4]) {
            char disp[512];
            snprintf(disp, sizeof disp, "[%s] %s (%sMB)",
                     fields[0], fields[1], fields[2]);
            gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(g_chat_models),
                                     fields[4], disp);
            n++;
        }
        line = strtok_r(NULL, "\n", &save);
    }
    free(list);
    if (status_label) {
        char msg[128]; snprintf(msg, sizeof msg, "%d models loaded", n);
        gtk_label_set_text(GTK_LABEL(status_label), msg);
    }
}

/* ==================== PRO CHAT HELPERS ==================== */
static GtkWidget *g_chat_engines_status;

static int pro_cmd_exists(const char *cmd) {
    char buf[256];
    snprintf(buf, sizeof buf, "command -v %s >/dev/null 2>&1", cmd);
    return system(buf) == 0;
}

static int pro_training_running(void) {
    return system("pgrep -x sage-train >/dev/null 2>&1") == 0;
}

static const char *pro_engine_for_model(const char *path) {
    if (!path || !*path) return NULL;
    size_t L = strlen(path);
    if (L >= 5 && !strcmp(path+L-5, ".lora")) {
        if (pro_cmd_exists("namek-chat")) return "namek-chat";
        return NULL;
    }
    if (L >= 5 && !strcmp(path+L-5, ".gguf")) {
        if (pro_cmd_exists("llamafile"))  return "llamafile";
        if (pro_cmd_exists("llama-cli"))  return "llama-cli";
        if (pro_cmd_exists("sage"))       return "sage";
        return NULL;
    }
    if (L >= 11 && !strcmp(path+L-11, ".safetensors")) {
        if (pro_cmd_exists("sage"))       return "sage";
        if (pro_cmd_exists("namek-chat")) return "namek-chat";
        return NULL;
    }
    if (L >= 4 && !strcmp(path+L-4, ".bin")) {
        if (pro_cmd_exists("namek-chat")) return "namek-chat";
        return NULL;
    }
    return NULL;
}

static void pro_update_engine_panel(void) {
    if (!g_chat_engines_status) return;
    GString *s = g_string_new("Engines: ");
    const char *engines[] = {"namek-chat","llamafile","llama-cli","llama-cpp","sage","sage1","sage11","ollama",NULL};
    for (int i = 0; engines[i]; i++)
        g_string_append_printf(s, "%s%s ", engines[i], pro_cmd_exists(engines[i]) ? "Y" : "-");
    if (pro_training_running())
        g_string_append(s, "| TRAINING ACTIVE (inference will slow it)");
    else
        g_string_append(s, "| training idle");
    gtk_label_set_text(GTK_LABEL(g_chat_engines_status), s->str);
    g_string_free(s, TRUE);
}

static void pro_refresh_engine_btn(GtkButton *b, gpointer d) { (void)b; (void)d; pro_update_engine_panel(); }

static void pro_kill_engine_btn(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    system("pkill -9 namek-chat 2>/dev/null; pkill -9 llamafile 2>/dev/null; "
           "pkill -9 llama-cli 2>/dev/null; pkill -9 sage 2>/dev/null");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "engine killed");
    pro_update_engine_panel();
}

static gboolean pro_deferred_chat_init(gpointer d) {
    (void)d;
    pro_update_engine_panel();
    return G_SOURCE_REMOVE;
}


/* ==================== PRO chat_send ==================== */

/* ============================================================
 * DYNAMIC CHAT — no hardcoded paths, env-var based, auto-discover
 * ============================================================ */
#include <ctype.h>

static GtkWidget *g_chat_engine_status;

/* Data dir honors PCTM_HOME, falls back to $HOME/.local/share/pc-truth-training */
static const char *pc_data_dir(void) {
    static char buf[512];
    const char *e = getenv("PCTM_HOME");
    if (e && *e) return e;
    const char *h = getenv("HOME");
    if (!h) h = ".";
    snprintf(buf, sizeof buf, "%s/.local/share/pc-truth-training", h);
    return buf;
}

/* Probe: does command exist anywhere in PATH? */
static int pc_exists(const char *cmd) {
    char buf[128];
    snprintf(buf, sizeof buf, "command -v %s >/dev/null 2>&1", cmd);
    return system(buf) == 0;
}

/* Probe: is python3 + torch importable? */
static int pc_has_torch(void) {
    if (!pc_exists("python3")) return 0;
    return system("python3 -c 'import torch' >/dev/null 2>&1") == 0;
}

/* Pick the right engine for a given model file extension */
static const char *pc_engine_for(const char *path) {
    if (!path || !*path) return NULL;
    size_t L = strlen(path);
    const char *ext = strrchr(path, '.');
    if (!ext) return NULL;

    if (!strcmp(ext, ".lora")) {
        return pc_exists("namek-chat") ? "namek-chat" : NULL;
    }
    if (!strcmp(ext, ".gguf")) {
        if (pc_exists("llamafile"))  return "llamafile";
        if (pc_exists("llama-cli"))  return "llama-cli";
        if (pc_exists("ollama"))     return "ollama";
        if (pc_exists("sage"))       return "sage";
        if (pc_exists("sage1"))      return "sage1";
        if (pc_exists("sage11"))     return "sage11";
        return NULL;
    }
    if (!strcmp(ext, ".safetensors")) {
        if (pc_has_torch())          return "torch";
        if (pc_exists("sage"))       return "sage";
        return NULL;
    }
    if (!strcmp(ext, ".bin") || !strcmp(ext, ".pt") || !strcmp(ext, ".pth")) {
        if (pc_has_torch())          return "torch";
        return NULL;
    }
    return NULL;
}

/* Refresh the engines status line */
static void pc_update_status(void) {
    if (!g_chat_engine_status) return;
    GString *s = g_string_new("");
    const char *engines[] = {
        "namek-chat", "llamafile", "llama-cli", "llama-cpp",
        "ollama", "sage", "sage1", "sage11", NULL
    };
    for (int i = 0; engines[i]; i++)
        g_string_append_printf(s, "%s%s ", engines[i],
            pc_exists(engines[i]) ? "Y" : "-");
    g_string_append_printf(s, "| torch %s | ",
        pc_has_torch() ? "Y" : "-");
    if (system("pgrep -x sage-train >/dev/null 2>&1") == 0)
        g_string_append(s, "TRAINING ACTIVE");
    else if (system("pgrep -f 'trainer.py' >/dev/null 2>&1") == 0)
        g_string_append(s, "PYTORCH TRAINING");
    else
        g_string_append(s, "training idle");
    gtk_label_set_text(GTK_LABEL(g_chat_engine_status), s->str);
    g_string_free(s, TRUE);
}

/* Discover models from training.conf's corpus_roots + common locations.
 * No hardcoded /home/mayuu paths — everything via env vars. */
static void pc_discover_models(void) {
    if (!g_chat_models) return;
    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(g_chat_models));

    /* Scan: data dir, PCTM_HOME-derived model store, $HOME/Downloads,
     * $HOME/GUFF/models, $HOME/.local/share/mayuunix-model-store,
     * plus any paths listed in config/model_paths.txt if it exists */
    char cmd[2048];
    snprintf(cmd, sizeof cmd,
        "{ "
        "  find '%s' -maxdepth 3 -type f \\( -name '*.lora' -o -name '*.gguf' -o -name '*.safetensors' -o -name '*.bin' \\) 2>/dev/null; "
        "  find \"$HOME/Downloads\" -maxdepth 2 -type f \\( -name '*.lora' -o -name '*.gguf' -o -name '*.safetensors' \\) 2>/dev/null; "
        "  find \"$HOME/GUFF/models\" -maxdepth 2 -type f \\( -name '*.lora' -o -name '*.gguf' -o -name '*.safetensors' \\) 2>/dev/null; "
        "  find \"$HOME/.local/share/mayuunix-model-store\" -maxdepth 3 -type f \\( -name '*.lora' -o -name '*.gguf' -o -name '*.safetensors' \\) 2>/dev/null; "
        "  [ -f '%s/config/model_paths.txt' ] && while read -r p; do "
        "    [ -d \"$p\" ] && find \"$p\" -maxdepth 2 -type f \\( -name '*.lora' -o -name '*.gguf' -o -name '*.safetensors' \\) 2>/dev/null; "
        "  done < '%s/config/model_paths.txt'; "
        "} | sort -u",
        pc_data_dir(), pc_data_dir(), pc_data_dir());

    char *list = run_shell(cmd);
    if (list && list[0]) {
        int n = 0;
        char *save = NULL;
        char *line = strtok_r(list, "\n", &save);
        while (line) {
            const char *engine = pc_engine_for(line);
            char disp[600];
            if (engine) {
                const char *base = strrchr(line, '/'); base = base ? base+1 : line;
                snprintf(disp, sizeof disp, "%s  →  %s", base, engine);
            } else {
                const char *base = strrchr(line, '/'); base = base ? base+1 : line;
                snprintf(disp, sizeof disp, "%s  →  (no engine)", base);
            }
            gtk_combo_box_text_append(GTK_COMBO_BOX_TEXT(g_chat_models), line, disp);
            n++;
            line = strtok_r(NULL, "\n", &save);
        }
        free(list);
        if (status_label) {
            char msg[128]; snprintf(msg, sizeof msg, "%d models discovered", n);
            gtk_label_set_text(GTK_LABEL(status_label), msg);
        }
    } else {
        if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "no models found");
    }
}

static void pc_refresh_btn(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    pc_discover_models();
    pc_update_status();
}

static void pc_kill_btn(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    /* Kill ALL inference engines but do NOT touch sage-train */
    system("pkill -9 -f 'namek-chat' 2>/dev/null; "
           "pkill -9 -f 'llamafile' 2>/dev/null; "
           "pkill -9 -f 'llama-cli' 2>/dev/null; "
           "pkill -9 -f 'ollama' 2>/dev/null; "
           "pkill -9 -f 'sage ' 2>/dev/null");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "engines killed");
    pc_update_status();
}

/* Periodic refresh — checks if training started/stopped so status stays current */
static gboolean pc_tick(gpointer d) {
    (void)d;
    pc_update_status();
    return G_SOURCE_CONTINUE;
}

/* Refresh models at startup, but AFTER window is shown */
static gboolean pc_deferred_init(gpointer d) {
    (void)d;
    pc_discover_models();
    pc_update_status();
    return G_SOURCE_REMOVE;
}


/* ============================================================
 * Replace chat_send with engine-auto-detect version
 * ============================================================ */
static void chat_send(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    const char *prompt = gtk_entry_get_text(GTK_ENTRY(g_chat_prompt));
    if (!prompt || !*prompt) {
        if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "enter prompt");
        return;
    }
    const char *path = gtk_combo_box_get_active_id(GTK_COMBO_BOX(g_chat_models));
    if (!path || !*path) {
        if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "select model first");
        return;
    }

    const char *engine = pc_engine_for(path);
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(g_chat_out));
    GtkTextIter end; gtk_text_buffer_get_end_iter(buf, &end);

    if (!engine) {
        char m[1024];
        snprintf(m, sizeof m,
            "\n>>> [%s]\n%s\n--- NO ENGINE ---\n"
            "  .lora         → install namek-chat\n"
            "  .gguf         → install llamafile / llama-cli / ollama / sage\n"
            "  .safetensors  → install python3 + torch, or sage\n",
            path, prompt);
        gtk_text_buffer_insert(buf, &end, m, -1);
        if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "no engine for this model type");
        return;
    }

    char hdr[1024];
    snprintf(hdr, sizeof hdr, "\n>>> [%s via %s]\n%s\n--- OUTPUT ---\n", path, engine, prompt);
    gtk_text_buffer_insert(buf, &end, hdr, -1);

    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "generating...");
    while (gtk_events_pending()) gtk_main_iteration();

    char cmd[4096];
    if (!strcmp(engine, "namek-chat")) {
        snprintf(cmd, sizeof cmd, "timeout 120 namek-chat '%s' '%s' 64 2>&1", path, prompt);
    } else if (!strcmp(engine, "llamafile")) {
        snprintf(cmd, sizeof cmd, "timeout 120 llamafile --cli -m '%s' -p '%s' -n 64 2>&1", path, prompt);
    } else if (!strcmp(engine, "llama-cli")) {
        snprintf(cmd, sizeof cmd, "timeout 120 llama-cli -m '%s' -p '%s' -n 64 2>&1", path, prompt);
    } else if (!strcmp(engine, "ollama")) {
        snprintf(cmd, sizeof cmd,
            "timeout 120 ollama run \"$(basename '%s' .gguf)\" '%s' 2>&1", path, prompt);
    } else if (!strncmp(engine, "sage", 4)) {
        snprintf(cmd, sizeof cmd, "timeout 120 sage '%s' '%s' 2>&1", path, prompt);
    } else if (!strcmp(engine, "torch")) {
        /* Uses a helper script that must exist: infer.py in PCTM data dir */
        snprintf(cmd, sizeof cmd,
            "[ -f '%s/infer.py' ] && timeout 120 python3 '%s/infer.py' '%s' '%s' "
            "|| echo 'torch is plugged but %s/infer.py is missing — write it first'",
            pc_data_dir(), pc_data_dir(), path, prompt, pc_data_dir());
    } else {
        snprintf(cmd, sizeof cmd, "echo 'unknown engine: %s'", engine);
    }

    char *out = run_shell(cmd);
    gtk_text_buffer_get_end_iter(buf, &end);
    gtk_text_buffer_insert(buf, &end, out ? out : "(no output)\n", -1);
    free(out);

    if (status_label) {
        char msg[256]; snprintf(msg, sizeof msg, "done via %s", engine);
        gtk_label_set_text(GTK_LABEL(status_label), msg);
    }
    pc_update_status();
}





/* ==================== PRO tab_chat ==================== */
/* ============================================================
 * Replace tab_chat with dynamic version
 * ============================================================ */
static GtkWidget *tab_chat(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 16);
    gtk_widget_set_margin_end(v, 16);
    gtk_widget_set_margin_top(v, 12);

    GtkWidget *h = gtk_label_new("Chat / inference");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);

    g_chat_engine_status = gtk_label_new("detecting engines...");
    gtk_widget_set_halign(g_chat_engine_status, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), g_chat_engine_status, FALSE, FALSE, 0);

    GtkWidget *r1 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r1), gtk_label_new("Model:"), FALSE, FALSE, 0);
    g_chat_models = gtk_combo_box_text_new();
    gtk_widget_set_size_request(g_chat_models, 400, -1);
    gtk_box_pack_start(GTK_BOX(r1), g_chat_models, TRUE, TRUE, 0);

    GtkWidget *refresh = gtk_button_new_with_label("Refresh all");
    g_signal_connect(refresh, "clicked", G_CALLBACK(pc_refresh_btn), NULL);
    gtk_box_pack_start(GTK_BOX(r1), refresh, FALSE, FALSE, 0);

    GtkWidget *kill = gtk_button_new_with_label("Kill engines");
    g_signal_connect(kill, "clicked", G_CALLBACK(pc_kill_btn), NULL);
    gtk_box_pack_start(GTK_BOX(r1), kill, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r1, FALSE, FALSE, 0);

    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    g_chat_out = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(g_chat_out), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(g_chat_out), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(g_chat_out), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(sw), g_chat_out);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);

    GtkWidget *r2 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    g_chat_prompt = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(g_chat_prompt), "Type a prompt...");
    gtk_box_pack_start(GTK_BOX(r2), g_chat_prompt, TRUE, TRUE, 0);
    GtkWidget *send = gtk_button_new_with_label("Send");
    g_signal_connect(send, "clicked", G_CALLBACK(chat_send), NULL);
    gtk_box_pack_start(GTK_BOX(r2), send, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r2, FALSE, FALSE, 0);

    /* Defer discovery + first engine probe until window is shown */
    g_idle_add((GSourceFunc)pc_deferred_init, NULL);
    g_timeout_add_seconds(3, pc_tick, NULL);
    return v;
}




static int g_refresh_counter = 0;
static gboolean tick_refresh(gpointer d) {
    (void)d;
    g_refresh_counter++;
    int page = gtk_notebook_get_current_page(GTK_NOTEBOOK(notebook));
    if (g_refresh_counter % 4 == 0) {
        char *ck = read_ckpt();
        if (ck) {
            char sb[512];
            long sh = 0, st = 0;
            char *l1 = strstr(ck, "shard="); if (l1) sh = atol(l1+6);
            char *l2 = strstr(ck, "step="); if (l2) st = atol(l2+5);
            snprintf(sb, sizeof sb, "Training: shard %ld, step %ld", sh, st);
            gtk_label_set_text(GTK_LABEL(status_label), sb);
            g_free(ck);
        }
    }
    if (page == 0 && (g_refresh_counter % 4 == 0)) dash_refresh_fast();
    else if (page == 3 && (g_refresh_counter % 8 == 0)) tr_refresh();
    else if (page == 12 && (g_refresh_counter % 8 == 0)) log_refresh();
    return G_SOURCE_CONTINUE;
}


/* ============================================================
 * NEW TAB: Hunts
 * ============================================================ */
static GtkWidget *g_hunt_status;
static GtkWidget *g_tool_output;
static void hunt_refresh_status(void) {
    char *out = run_shell("pctm status 2>&1 | head -10");
    if (g_hunt_status) {
        GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(g_hunt_status));
        gtk_text_buffer_set_text(buf, out ? out : "(no output)", -1);
    }
    free(out);
}
static void hunt_start_rch(void) {
    system("nohup $HOME/rch-harvest-capabilities.sh >/dev/null 2>&1 &");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "RCH started");
}
static void hunt_pause_rch(void) {
    system("pkill -TERM -f rch-harvest-capabilities.sh 2>/dev/null");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "RCH paused");
}
static void hunt_scan_now(void) {
    system("nohup pctm scan >/dev/null 2>&1 &");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "pctm scan started");
}
static void hunt_start_v3(void) {
    system("nohup $HOME/mayuunix-system-corpus-v3.sh >/dev/null 2>&1 &");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "v3 legacy scan started");
}
static void hunt_gc(void) {
    char *out = run_shell("pctm gc 2>&1");
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), out ? out : "gc done");
    free(out);
}
static void hunt_show_paused(void) {
    char *out = run_shell("cat $HOME/.config/rch/PAUSED_UNTIL 2>/dev/null");
    if (out && out[0]) {
        char cmd[256];
        snprintf(cmd, sizeof cmd, "date -d @%s '+%%Y-%%m-%%d %%H:%%M' 2>/dev/null", out);
        char *human = run_shell(cmd);
        if (status_label) {
            char msg[256];
            snprintf(msg, sizeof msg, "RCH paused until: %s", human ? human : out);
            gtk_label_set_text(GTK_LABEL(status_label), msg);
        }
        free(human);
    } else {
        if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "(no pause date set)");
    }
    free(out);
}
static GtkWidget *tab_hunts(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 16);
    gtk_widget_set_margin_end(v, 16);
    gtk_widget_set_margin_top(v, 12);
    gtk_widget_set_margin_bottom(v, 12);

    GtkWidget *l1 = gtk_label_new("External RCH (HuggingFace corpora):");
    gtk_widget_set_halign(l1, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l1, FALSE, FALSE, 0);
    GtkWidget *r1 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("Start RCH", hunt_start_rch), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("Pause RCH", hunt_pause_rch), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("Show pause date", hunt_show_paused), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r1, FALSE, FALSE, 0);

    GtkWidget *l2 = gtk_label_new("Internal corpus (pctm scan):");
    gtk_widget_set_halign(l2, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l2, FALSE, FALSE, 0);
    GtkWidget *r2 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("Scan now", hunt_scan_now), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("Legacy v3", hunt_start_v3), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("GC stale", hunt_gc), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r2, FALSE, FALSE, 0);

    GtkWidget *l3 = gtk_label_new("Current pctm status:");
    gtk_widget_set_halign(l3, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l3, FALSE, FALSE, 0);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    g_hunt_status = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(g_hunt_status), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(g_hunt_status), TRUE);
    gtk_container_add(GTK_CONTAINER(sw), g_hunt_status);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    return v;
}

/* ============================================================
 * NEW TAB: Constitution
 * ============================================================ */
static GtkWidget *g_const_text;
static GtkWidget *g_const_info;
static void const_load(void) {
    char *txt = read_file("/home/mayuu/.local/share/pc-truth-training/config/constitution.train.txt", 65536);
    if (g_const_text) {
        GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(g_const_text));
        gtk_text_buffer_set_text(buf, txt ? txt : "(missing)", -1);
    }
    if (g_const_info) {
        char msg[128];
        snprintf(msg, sizeof msg, "%zu bytes", txt ? strlen(txt) : 0);
        gtk_label_set_text(GTK_LABEL(g_const_info), msg);
    }
    free(txt);
}
static void const_save(void) {
    if (!g_const_text) return;
    GtkTextIter start, end;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(g_const_text));
    gtk_text_buffer_get_bounds(buf, &start, &end);
    char *text = gtk_text_buffer_get_text(buf, &start, &end, FALSE);
    FILE *f = fopen("/home/mayuu/.local/share/pc-truth-training/config/constitution.train.txt", "w");
    if (f) { if (text) fputs(text, f); fclose(f); }
    if (text) g_free(text);
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "constitution saved");
}
static GtkWidget *tab_constitution(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 16);
    gtk_widget_set_margin_end(v, 16);
    gtk_widget_set_margin_top(v, 12);
    gtk_widget_set_margin_bottom(v, 12);
    GtkWidget *l = gtk_label_new("constitution.train.txt (prepended to every training sequence):");
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l, FALSE, FALSE, 0);
    g_const_info = gtk_label_new("loading...");
    gtk_widget_set_halign(g_const_info, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), g_const_info, FALSE, FALSE, 0);
    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Reload", const_load), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Save", const_save), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    g_const_text = gtk_text_view_new();
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(g_const_text), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(g_const_text), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(sw), g_const_text);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    return v;
}

/* ============================================================
 * NEW TAB: Tools (MayuuniX binaries + diagnostics)
 * ============================================================ */
static void tool_run_help(const char *label, const char *cmd) {
    char full[512];
    snprintf(full, sizeof full, "%s --help 2>&1 | head -20", cmd);
    char *out = run_shell(full);
    if (status_label) {
        char msg[256];
        snprintf(msg, sizeof msg, "%s: %s", label, out ? out : "(no output)");
        char *nl = strchr(msg, '\n');
        if (nl) *nl = 0;
        gtk_label_set_text(GTK_LABEL(status_label), msg);
    }
    free(out);
}
static void tool_launch_term(const char *cmd) {
    char full[512];
    snprintf(full, sizeof full, "x-terminal-emulator -e %s &", cmd);
    system(full);
}
static void tool_mxcc(void)   { tool_run_help("mxcc",   "mxcc"); }
static void tool_mvcs(void)   { tool_run_help("mvcs",   "mvcs"); }
static void tool_mxuti(void)  { tool_run_help("mxuti",  "mxuti"); }
static void tool_pctm(void)   { tool_run_help("pctm",   "pctm"); }
static void tool_bellows(void){ tool_run_help("bellows","bellows"); }
static void tool_backend(void){ tool_run_help("backend","namek-backend-detect"); }
static void tool_launch_mxcc(void)  { tool_launch_term("mxcc"); }
static void tool_launch_mvcs(void)  { tool_launch_term("mvcs"); }
static void tool_launch_mxuti(void) { tool_launch_term("mxuti-gui"); }
static void tool_launch_ai_forge(void) { system("mx-ai-forge >/dev/null 2>&1 &"); }
static void tool_bellows_doctor(void) {
    char *out = run_shell("bellows doctor 2>&1 | head -30");
    if (g_tool_output) {
        GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(g_tool_output));
        gtk_text_buffer_set_text(buf, out ? out : "(no output)", -1);
    }
    free(out);
}
static GtkWidget *tab_tools(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 16);
    gtk_widget_set_margin_end(v, 16);
    gtk_widget_set_margin_top(v, 12);
    gtk_widget_set_margin_bottom(v, 12);
    GtkWidget *l1 = gtk_label_new("MayuuniX tools (click to open terminal):");
    gtk_widget_set_halign(l1, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l1, FALSE, FALSE, 0);
    GtkWidget *r1 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("mxcc (compiler)", tool_launch_mxcc), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("mvcs (VCS)", tool_launch_mvcs), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("mxuti (UI)", tool_launch_mxuti), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r1), btn_fn("AI Forge (GUI)", tool_launch_ai_forge), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r1, FALSE, FALSE, 0);
    GtkWidget *l2 = gtk_label_new("Diagnostics (inline output in status bar):");
    gtk_widget_set_halign(l2, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l2, FALSE, FALSE, 0);
    GtkWidget *r2 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("mxcc --help", tool_mxcc), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("mvcs --help", tool_mvcs), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("mxuti --help", tool_mxuti), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("pctm help", tool_pctm), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("bellows help", tool_bellows), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("backend detect", tool_backend), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(r2), btn_fn("bellows doctor", tool_bellows_doctor), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r2, FALSE, FALSE, 0);
    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    g_tool_output = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(g_tool_output), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(g_tool_output), TRUE);
    gtk_container_add(GTK_CONTAINER(sw), g_tool_output);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);
    return v;
}


/* ==================== DOCTOR: full health check ==================== */
static GtkWidget *doctor_view;

static void doctor_check(GtkWidget *out, const char *label, const char *cmd,
                         const char *success_pattern) {
    char *result = run_shell(cmd);
    int ok = 0;
    if (result && result[0]) {
        if (!success_pattern || strstr(result, success_pattern)) ok = 1;
    }
    char line[1024];
    snprintf(line, sizeof line, "[%s] %-38s %s",
        ok ? "✓" : "✗", label,
        result ? (result[0] ? (strchr(result,'\n') ? "(present)" : result) : "(empty)") : "(missing)");
    if (strchr(line, '\n')) *strchr(line, '\n') = 0;
    gtk_text_buffer_insert(gtk_text_view_get_buffer(GTK_TEXT_VIEW(out)), 
        &(GtkTextIter){0}, line, -1);
    gtk_text_buffer_insert(gtk_text_view_get_buffer(GTK_TEXT_VIEW(out)),
        &(GtkTextIter){0}, "\n", -1);
    free(result);
}

static void doctor_run_full(void) {
    if (!doctor_view) return;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(doctor_view));
    gtk_text_buffer_set_text(buf, "", -1);
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(buf, &end);

    g_string_helper:
    ;
    GString *s = g_string_new("");
    char *r;
    char line[1024];

    g_string_append(s, "═══════════════════════════════════════════════════════════\n");
    g_string_append(s, "  PCTM DOCTOR — full pipeline health check\n");
    g_string_append(s, "═══════════════════════════════════════════════════════════\n\n");

    /* --- Model files --- */
    g_string_append(s, "── MODEL FILES ──\n");
    r = run_shell("ls $HOME/models/smollm2-135m/config.json 2>/dev/null && echo OK");
    snprintf(line, sizeof line, "  [%s] model directory\n", (r && strstr(r,"OK")) ? "✓" : "✗");
    g_string_append(s, line); free(r);
    r = run_shell("du -sh $HOME/models/smollm2-135m 2>/dev/null | cut -f1");
    snprintf(line, sizeof line, "      size: %s\n", (r && r[0]) ? r : "MISSING");
    g_string_append(s, line); free(r);

    r = run_shell("ls $HOME/Downloads/vocab.json 2>/dev/null && echo OK");
    snprintf(line, sizeof line, "  [%s] vocab.json\n", (r && strstr(r,"OK")) ? "✓" : "✗");
    g_string_append(s, line); free(r);

    /* --- Training state --- */
    g_string_append(s, "\n── TRAINING STATE ──\n");
    r = run_shell("cat $HOME/.local/share/pc-truth-training/train.ckpt 2>/dev/null | tr '\\n' ' '");
    snprintf(line, sizeof line, "  ckpt: %s\n", (r && r[0]) ? r : "(no ckpt)");
    g_string_append(s, line); free(r);

    r = run_shell("ls -la $HOME/.local/share/pc-truth-training/grobe.lora 2>/dev/null | awk '{print $5, $6, $7, $8}'");
    snprintf(line, sizeof line, "  grobe.lora: %s\n", (r && r[0]) ? r : "(missing)");
    g_string_append(s, line); free(r);

    r = run_shell("xxd $HOME/.local/share/pc-truth-training/grobe.lora 2>/dev/null | head -1 | cut -c1-50");
    snprintf(line, sizeof line, "  header: %s\n", (r && r[0]) ? r : "(missing)");
    g_string_append(s, line); free(r);

    /* --- Trainers --- */
    g_string_append(s, "\n── TRAINERS ──\n");
    r = run_shell("pgrep -x sage-train >/dev/null && echo RUNNING || echo stopped");
    snprintf(line, sizeof line, "  [%s] sage-train: %s\n", (r && strstr(r,"RUNNING")) ? "●" : "○", r ? r : "?");
    g_string_append(s, line); free(r);

    r = run_shell("pgrep -f grobe_trainer.py >/dev/null && echo RUNNING || echo stopped");
    snprintf(line, sizeof line, "  [%s] grobe_trainer.py: %s\n", (r && strstr(r,"RUNNING")) ? "●" : "○", r ? r : "?");
    g_string_append(s, line); free(r);

    /* --- Engines --- */
    g_string_append(s, "\n── INFERENCE ENGINES ──\n");
    const char *eng[] = {"namek-chat","sage","sage1","sage11",NULL};
    for (int i = 0; eng[i]; i++) {
        snprintf(line, sizeof line, "command -v %s 2>/dev/null", eng[i]);
        r = run_shell(line);
        snprintf(line, sizeof line, "  [%s] %-12s %s\n", (r && r[0]) ? "✓" : "✗", eng[i], (r && r[0]) ? r : "");
        g_string_append(s, line); free(r);
    }

    /* --- Python/torch --- */
    g_string_append(s, "\n── PYTHON / TORCH ──\n");
    r = run_shell("test -f $HOME/train_env/bin/activate && echo OK");
    snprintf(line, sizeof line, "  [%s] venv ~/train_env\n", (r && strstr(r,"OK")) ? "✓" : "✗");
    g_string_append(s, line); free(r);

    r = run_shell("source $HOME/train_env/bin/activate 2>/dev/null && python3 -c 'import torch; print(torch.__version__)' 2>/dev/null");
    snprintf(line, sizeof line, "  [%s] torch %s\n", (r && r[0]) ? "✓" : "✗", (r && r[0]) ? r : "");
    g_string_append(s, line); free(r);

    /* --- Database --- */
    g_string_append(s, "\n── DATABASE ──\n");
    r = run_shell("ls -lh $HOME/.local/share/pc-truth-training/database/training.db 2>/dev/null | awk '{print $5}'");
    snprintf(line, sizeof line, "  training.db: %s\n", (r && r[0]) ? r : "(missing)");
    g_string_append(s, line); free(r);

    r = run_shell("sqlite3 $HOME/.local/share/pc-truth-training/database/training.db 'SELECT COUNT(*) FROM corpus_files' 2>/dev/null");
    snprintf(line, sizeof line, "  corpus_files: %s rows\n", (r && r[0]) ? r : "?");
    g_string_append(s, line); free(r);

    /* --- Shards --- */
    g_string_append(s, "\n── SHARDS ──\n");
    r = run_shell("ls $HOME/.local/share/pc-truth-training/shards/gold 2>/dev/null | wc -l");
    snprintf(line, sizeof line, "  gold: %s\n", (r && r[0]) ? r : "0");
    g_string_append(s, line); free(r);
    r = run_shell("du -sh $HOME/.local/share/pc-truth-training/shards 2>/dev/null | cut -f1");
    snprintf(line, sizeof line, "  total: %s\n", (r && r[0]) ? r : "?");
    g_string_append(s, line); free(r);

    /* --- Constitution --- */
    g_string_append(s, "\n── CONSTITUTION ──\n");
    r = run_shell("wc -c < $HOME/.local/share/pc-truth-training/config/constitution.train.txt 2>/dev/null");
    snprintf(line, sizeof line, "  train.txt: %s bytes\n", (r && r[0]) ? r : "MISSING");
    g_string_append(s, line); free(r);

    /* --- Disk / system --- */
    g_string_append(s, "\n── SYSTEM ──\n");
    r = run_shell("df -h $HOME | tail -1 | awk '{print $4 \" free / \" $2}'");
    snprintf(line, sizeof line, "  disk: %s\n", (r && r[0]) ? r : "?");
    g_string_append(s, line); free(r);

    r = run_shell("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null | awk '{print $1/1000 \"°C\"}'");
    snprintf(line, sizeof line, "  CPU temp: %s\n", (r && r[0]) ? r : "?");
    g_string_append(s, line); free(r);

    r = run_shell("free -m | grep Mem | awk '{print $7 \" MB available\"}'");
    snprintf(line, sizeof line, "  RAM: %s\n", (r && r[0]) ? r : "?");
    g_string_append(s, line); free(r);

    g_string_append(s, "\n═══════════════════════════════════════════════════════════\n");

    gtk_text_buffer_set_text(buf, s->str, -1);
    g_string_free(s, TRUE);
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), "doctor complete");
}

static GtkWidget *tab_doctor_pro(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 16);
    gtk_widget_set_margin_end(v, 16);
    gtk_widget_set_margin_top(v, 12);

    GtkWidget *l = gtk_label_new("Doctor — full pipeline health check");
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l, FALSE, FALSE, 0);

    GtkWidget *r = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_box_pack_start(GTK_BOX(r), btn_fn("Run full check", doctor_run_full), FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(v), r, FALSE, FALSE, 0);

    GtkWidget *sw = gtk_scrolled_window_new(NULL, NULL);
    doctor_view = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(doctor_view), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(doctor_view), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(doctor_view), GTK_WRAP_WORD_CHAR);
    gtk_container_add(GTK_CONTAINER(sw), doctor_view);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_pack_start(GTK_BOX(v), sw, TRUE, TRUE, 0);

    return v;
}

int main(int argc, char **argv) {
    gtk_init(&argc, &argv);
    const char *ov = getenv("PCTM_HOME");
    if (ov) snprintf(data_dir, sizeof data_dir, "%s", ov);
    else snprintf(data_dir, sizeof data_dir,
                  "%s/.local/share/pc-truth-training", g_get_home_dir());
    GtkWidget *win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(win), "PC-Truth — Training Dashboard");
    gtk_window_set_default_size(GTK_WINDOW(win), WIN_W, WIN_H);
    g_signal_connect(win, "destroy", G_CALLBACK(gtk_main_quit), NULL);
    apply_theme("mayuunix");
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    GtkWidget *hdr = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_set_margin_start(hdr, 16);
    gtk_widget_set_margin_top(hdr, 10);
    gtk_widget_set_margin_bottom(hdr, 10);
    GtkWidget *title = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(title),
        "<span size='x-large' weight='bold' color='#F9A825'>NAMEK</span>  "
        "<span size='small' color='#707070'>PC-Truth LoRA Trainer v1.0.2</span>");
    gtk_widget_set_halign(title, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(hdr), title, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(v), hdr, FALSE, FALSE, 0);
    notebook = gtk_notebook_new();
    gtk_notebook_set_tab_pos(GTK_NOTEBOOK(notebook), GTK_POS_LEFT);
    gtk_box_pack_start(GTK_BOX(v), notebook, TRUE, TRUE, 0);
    struct { const char *name; GtkWidget *(*fn)(void); } tabs[] = {
        {"Dashboard",   tab_dashboard},
        {"Corpus",      tab_corpus},
        {"Models",      tab_models},
        {"Training",    tab_training},
        {"Scheduler",   tab_scheduler},
        {"Recovery",    tab_recovery},
        {"History",     tab_history},
        {"Throughput",  tab_throughput},
        {"Routing",     tab_routing},
        {"Settings",    tab_settings},
        {"Themes",      tab_themes},
        {"Permissions", tab_permissions},
        {"Logs",        tab_logs},
        {"Runtime",     tab_runtime},
        {"Chat",        tab_chat},
        {"Hunts",       tab_hunts},
        {"Constitution", tab_constitution},
        {"Tools",        tab_tools},
        {"Doctor",       tab_doctor_pro},
        {"About",       tab_about},
        {NULL, NULL}
    };
    for (int i = 0; tabs[i].name; i++)
        gtk_notebook_append_page(GTK_NOTEBOOK(notebook), tabs[i].fn(),
                                 gtk_label_new(tabs[i].name));
    GtkWidget *sb = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_widget_set_margin_start(sb, 16);
    gtk_widget_set_margin_top(sb, 4);
    gtk_widget_set_margin_bottom(sb, 6);
    status_label = gtk_label_new("ready");
    gtk_widget_set_halign(status_label, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(sb), status_label, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(v), sb, FALSE, FALSE, 0);
    gtk_container_add(GTK_CONTAINER(win), v);
    gtk_widget_show_all(win);
    /* dash_refresh() deferred — tick_refresh fires in 2s */
    g_timeout_add_seconds(2, tick_refresh, NULL);
    gtk_main();
    return 0;
}
