#include <darknet.h>
#include <errno.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(float) == 4, "Expected 32-bit floats");
static const float threshold = 0.25f, hierarchy = 0.5f, nms = 0.45f;

static void fail(const char *path)
{
    perror(path);
    exit(EXIT_FAILURE);
}

static FILE *output(const char *name)
{
    FILE *fp = fopen(name, "wb");
    if (!fp) fail(name);
    return fp;
}

static void tensor(const char *name, const float *values, size_t count)
{
    FILE *fp = output(name);
    if (fwrite(values, sizeof(float), count, fp) != count || fclose(fp)) fail(name);
}

static void write_heads(const network *net)
{
    int index = 0;
    for (int i = 1; i < net->n; ++i) {
        const layer *head = &net->layers[i];
        if (head->type != DETECTION && head->type != REGION && head->type != YOLO)
            continue;
        const layer *raw = &net->layers[i - 1];
        char name[32];
        snprintf(name, sizeof(name), "head%d.bin", index++);
        tensor(name, raw->output, raw->outputs);
        // get_network_boxes multiplies probabilities in place for tree models.
        if (head->type == REGION && head->softmax_tree)
            tensor("region.bin", head->output, head->outputs);
    }
}

static void write_detections(network *net, int w, int h, int relative)
{
    int count = 0;
    int classes = net->layers[net->n - 1].classes;
    detection *dets = get_network_boxes(net, w, h, threshold, hierarchy, NULL,
                                        relative, &count);
    do_nms_sort(dets, count, classes, nms);
    const char *name = "detections.json";
    FILE *fp = output(name);
    fputs("[", fp);
    int emitted = 0;
    for (int i = 0; i < count; ++i) {
        box b = dets[i].bbox;
        for (int c = 0; c < classes; ++c) {
            float score = dets[i].prob[c];
            if (!(score > threshold)) continue;
            if (!isfinite(score) || !isfinite(b.x) || !isfinite(b.y) ||
                !isfinite(b.w) || !isfinite(b.h)) {
                fprintf(stderr, "Non-finite detection for class %d\n", c);
                exit(EXIT_FAILURE);
            }
            fprintf(fp, "%s\n  {\"classId\":%d,\"score\":%.9g,"
                        "\"x\":%.9g,\"y\":%.9g,\"w\":%.9g,\"h\":%.9g}",
                    emitted++ ? "," : "", c, score, b.x, b.y, b.w, b.h);
        }
    }
    fputs("\n]\n", fp);
    if (ferror(fp) || fclose(fp)) fail(name);
    free_detections(dets, count);
}

int main(int argc, char **argv)
{
    if (argc != 5 || !argv[2][0]) {
        fprintf(stderr, "Usage: %s <cfg> <weights> <image> <outdir>\n", argv[0]);
        return EXIT_FAILURE;
    }
    network *net = load_network(argv[1], argv[2], 0);
    if (net->batch != 1 || net->c != 3 || net->n < 2) {
        fprintf(stderr, "Expected a batch-one RGB network\n");
        return EXIT_FAILURE;
    }
    LAYER_TYPE last = net->layers[net->n - 1].type;
    if (last != DETECTION && last != REGION && last != YOLO) {
        fprintf(stderr, "Expected a detection, region or yolo output layer\n");
        return EXIT_FAILURE;
    }
    int v1 = last == DETECTION;
    image original = load_image_color(argv[3], 0, 0);
    image input = v1 ? resize_image(original, net->w, net->h)
                     : letterbox_image(original, net->w, net->h);
    if (mkdir(argv[4], 0755) && errno != EEXIST) fail(argv[4]);
    if (chdir(argv[4])) fail(argv[4]);
    tensor("images.bin", input.data, net->inputs);
    network_predict(net, input.data);
    write_heads(net);
    write_detections(net, v1 ? 1 : original.w, v1 ? 1 : original.h, !v1);
    free_image(input);
    free_image(original);
    free_network(net);
    return EXIT_SUCCESS;
}
