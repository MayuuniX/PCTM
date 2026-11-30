/* namek_about.c — NAMEK minimal GUI v1.0.3
 * Compile: gcc namek_about.c $(pkg-config --cflags --libs gtk+-3.0) -o namek-gui
 */
#include <gtk/gtk.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char data_dir[1024];
static GtkWidget *status_label;

static char *read_file(const char *path, long max) {
    FILE *f = fopen(path, "r");
    if (!f) return g_strdup("(missing)\n");
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz > max) fseek(f, sz - max, SEEK_SET);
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

static void set_status(void) {
    char *ck = read_ckpt();
    if (!ck) return;
    long sh = 0, st = 0;
    char *l1 = strstr(ck, "shard="); if (l1) sh = atol(l1 + 6);
    char *l2 = strstr(ck, "step=");  if (l2) st = atol(l2 + 5);
    char msg[512];
    snprintf(msg, sizeof msg,
        "Training: shard %ld, step %ld  |  log: /var/log/namek.log", sh, st);
    if (status_label) gtk_label_set_text(GTK_LABEL(status_label), msg);
    g_free(ck);
}

static void on_refresh(GtkButton *b, gpointer d) {
    (void)b; (void)d;
    set_status();
}

static GtkWidget *build_about_tab(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 20);
    gtk_widget_set_margin_end(v, 20);
    gtk_widget_set_margin_top(v, 16);
    gtk_widget_set_margin_bottom(v, 16);

    GtkWidget *title = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(title),
        "<span size='xx-large' weight='bold' color='#F9A825'>NAMEK</span>\n"
        "<span size='large'>Neural Architecture for Model Education, Knowledge and Training</span>\n"
        "<span size='small' color='#707070'>Minimal GUI v1.0.3</span>");
    gtk_widget_set_halign(title, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), title, FALSE, FALSE, 0);

    const char *txt =
        "\n"
        "WHAT NAMEK IS\n"
        "  The application. The training system. The pipeline that prepares\n"
        "  the corpus, manages training, and orchestrates the local model.\n"
        "\n"
        "WHAT NAMEK IS NOT\n"
        "  The model itself. The model's personality is Grobe.\n"
        "  NAMEK trains Grobe.\n"
        "\n"
        "CULTURAL ASSOCIATIONS (not the meaning)\n"
        "  Japanese: namekuji (ナメクジ) — slug\n"
        "  Dragon Ball: Namek — home planet of the Namekian race\n"
        "  Chinese: 那美克星 (Namèikè Xīng) — phonetic rendering of Planet Namek\n"
        "  These are associations, not the meaning. The engineering meaning\n"
        "  is the backronym above.\n"
        "\n"
        "ORIGIN\n"
        "  Created by Mayuu Fidelis Mthethwa for the MayuuniX ecosystem.\n"
        "  Born from frustration with big-tech telemetry, subscriptions,\n"
        "  cloud dependency, and the absence of an African local model\n"
        "  serving the individual.\n"
        "\n"
        "COMPONENTS\n"
        "  NAMEK     — application layer (this project)\n"
        "  Grobe     — model personality trained inside NAMEK\n"
        "  RCH       — Reverse Corpus Harvesting, the training method\n"
        "  PC-Truth  — the training manager backend\n"
        "\n"
        "TRAINING METHOD: RCH — REVERSE CORPUS HARVESTING\n"
        "  Local data harvested from the owner's PC, deduplicated,\n"
        "  ranked gold/silver/bronze, chunked into 1MB shards, trained\n"
        "  via LoRA on the same machine. No cloud. No telemetry.\n"
        "  No subscription. No hallucinating compute.\n"
        "\n"
        "FILES\n"
        "  ~/.local/share/pc-truth-training/\n"
        "    config/constitution.train.txt   — training primer\n"
        "    config/constitution.infer.txt   — inference primer\n"
        "    shards/gold/*.txt               — 66,671 shards\n"
        "    train.ckpt                      — training position\n"
        "    grobe.lora                      — LoRA weights\n"
        "  /var/log/namek.log                — training log\n"
        "\n"
        "CORE PRINCIPLE\n"
        "  Local knowledge over remote guessing.\n"
        "  Evidence over confidence.\n"
        "  Engineering over marketing.\n"
        "  Ownership over dependency.\n"
        "  Accuracy over performance.\n"
        "\n"
        "NAMEK trains Grobe. Grobe is MayuuniX.\n"
        "Local intelligence built for the individual.\n"
        "\n"
        "Copyright (c) 2026 Mayuuej.\n"
        "MayuuniX Open Licence v1.0. South Africa.\n";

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

static GtkWidget *build_status_tab(void) {
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_start(v, 20);
    gtk_widget_set_margin_end(v, 20);
    gtk_widget_set_margin_top(v, 16);
    gtk_widget_set_margin_bottom(v, 16);

    GtkWidget *h = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(h),
        "<span size='x-large' weight='bold'>Training Status</span>");
    gtk_widget_set_halign(h, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), h, FALSE, FALSE, 0);

    GtkWidget *l1 = gtk_label_new("Position (train.ckpt):");
    gtk_widget_set_halign(l1, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l1, FALSE, FALSE, 0);

    GtkWidget *ckpt_view = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(ckpt_view), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(ckpt_view), TRUE);
    GtkWidget *sw1 = gtk_scrolled_window_new(NULL, NULL);
    gtk_widget_set_size_request(sw1, -1, 100);
    gtk_container_add(GTK_CONTAINER(sw1), ckpt_view);
    gtk_box_pack_start(GTK_BOX(v), sw1, FALSE, FALSE, 0);

    char *ck = read_ckpt();
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(ckpt_view));
    gtk_text_buffer_set_text(buf, ck ? ck : "", -1);
    g_free(ck);

    GtkWidget *l2 = gtk_label_new("Log tail (/var/log/namek.log):");
    gtk_widget_set_halign(l2, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(v), l2, FALSE, FALSE, 0);

    GtkWidget *log_view = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(log_view), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(log_view), TRUE);
    GtkWidget *sw2 = gtk_scrolled_window_new(NULL, NULL);
    gtk_widget_set_vexpand(sw2, TRUE);
    gtk_container_add(GTK_CONTAINER(sw2), log_view);
    gtk_box_pack_start(GTK_BOX(v), sw2, TRUE, TRUE, 0);

    char *lg = read_file("/var/log/namek.log", 8192);
    char *last = lg;
    if (lg && strlen(lg) > 4096) last = lg + strlen(lg) - 4096;
    GtkTextBuffer *buf2 = gtk_text_view_get_buffer(GTK_TEXT_VIEW(log_view));
    gtk_text_buffer_set_text(buf2, last ? last : "", -1);
    g_free(lg);

    return v;
}

int main(int argc, char **argv) {
    gtk_init(&argc, &argv);

    const char *ov = getenv("PCTM_HOME");
    if (ov) snprintf(data_dir, sizeof data_dir, "%s", ov);
    else snprintf(data_dir, sizeof data_dir,
                  "%s/.local/share/pc-truth-training", g_get_home_dir());

    GtkWidget *win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(win), "NAMEK — Identity");
    gtk_window_set_default_size(GTK_WINDOW(win), 900, 700);
    g_signal_connect(win, "destroy", G_CALLBACK(gtk_main_quit), NULL);

    GtkCssProvider *css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(css,
        "window{background-color:#141414;color:#f5f0e8;}"
        "label{color:#f5f0e8;}"
        "button{background-image:none;background-color:#1c1c22;"
        "  color:#f5f0e8;border:1px solid #404044;border-radius:4px;"
        "  padding:6px 12px;}"
        "button:hover{background-color:#2D6A4F;border-color:#F9A825;}"
        "notebook tab{background-color:#1c1c22;color:#f5f0e8;padding:8px 12px;}"
        "notebook tab:checked{background-color:#1A3C34;color:#F9A825;}"
        "textview{background-color:#1c1c22;color:#f5f0e8;"
        "  font-family:monospace;font-size:10pt;}", -1, NULL);
    gtk_style_context_add_provider_for_screen(gdk_screen_get_default(),
        GTK_STYLE_PROVIDER(css), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);

    GtkWidget *vbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);

    GtkWidget *hdr = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_set_margin_start(hdr, 16);
    gtk_widget_set_margin_top(hdr, 10);
    gtk_widget_set_margin_bottom(hdr, 10);
    GtkWidget *title = gtk_label_new(NULL);
    gtk_label_set_markup(GTK_LABEL(title),
        "<span size='x-large' weight='bold' color='#F9A825'>NAMEK</span>  "
        "<span size='small' color='#707070'>Minimal GUI</span>");
    gtk_widget_set_halign(title, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(hdr), title, TRUE, TRUE, 0);
    GtkWidget *refresh = gtk_button_new_with_label("Refresh");
    g_signal_connect(refresh, "clicked", G_CALLBACK(on_refresh), NULL);
    gtk_box_pack_start(GTK_BOX(hdr), refresh, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(vbox), hdr, FALSE, FALSE, 0);

    GtkWidget *nb = gtk_notebook_new();
    gtk_box_pack_start(GTK_BOX(vbox), nb, TRUE, TRUE, 0);

    gtk_notebook_append_page(GTK_NOTEBOOK(nb), build_status_tab(),
                             gtk_label_new("Status"));
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), build_about_tab(),
                             gtk_label_new("About"));

    GtkWidget *sb = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_widget_set_margin_start(sb, 16);
    gtk_widget_set_margin_top(sb, 4);
    gtk_widget_set_margin_bottom(sb, 6);
    status_label = gtk_label_new("NAMEK ready");
    gtk_widget_set_halign(status_label, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(sb), status_label, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(vbox), sb, FALSE, FALSE, 0);

    gtk_container_add(GTK_CONTAINER(win), vbox);
    gtk_widget_show_all(win);
    set_status();
    gtk_main();
    return 0;
}
