#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <drm.h>
#include <drm_fourcc.h>
#include <drm_mode.h>

static void die(const char *msg) {
    fprintf(stderr, "%s: %s\n", msg, strerror(errno));
    exit(1);
}

static int read_full(int fd, unsigned char *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, buf + done, len - done);
        if (n == 0) {
            return done == 0 ? 0 : -1;
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        done += (size_t)n;
    }
    return 1;
}

static void mark_framebuffer_dirty(int fd, uint32_t fb_id, int width, int height) {
    static int dirtyfb_supported = 1;
    if (!dirtyfb_supported) {
        return;
    }

    struct drm_clip_rect clip;
    memset(&clip, 0, sizeof(clip));
    clip.x2 = (uint16_t)width;
    clip.y2 = (uint16_t)height;

    struct drm_mode_fb_dirty_cmd dirty;
    memset(&dirty, 0, sizeof(dirty));
    dirty.fb_id = fb_id;
    dirty.num_clips = 1;
    dirty.clips_ptr = (uint64_t)(uintptr_t)&clip;

    if (ioctl(fd, DRM_IOCTL_MODE_DIRTYFB, &dirty) < 0) {
        if (errno == EINVAL || errno == ENOSYS || errno == EOPNOTSUPP || errno == ENOTTY) {
            fprintf(stderr, "DIRTYFB unsupported: %s\n", strerror(errno));
            dirtyfb_supported = 0;
            return;
        }
        fprintf(stderr, "DIRTYFB warning: %s\n", strerror(errno));
    }
}

static int parse_int_arg(int argc, char **argv, const char *name, int fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], name) == 0) {
            return atoi(argv[i + 1]);
        }
    }
    return fallback;
}

static const char *parse_str_arg(int argc, char **argv, const char *name, const char *fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], name) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int main(int argc, char **argv) {
    const char *device = parse_str_arg(argc, argv, "--device", "/dev/dri/card1");
    int target_width = parse_int_arg(argc, argv, "--width", 800);
    int target_height = parse_int_arg(argc, argv, "--height", 480);

    int fd = open(device, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        die("open DRM device");
    }
    if (ioctl(fd, DRM_IOCTL_SET_MASTER, 0) < 0) {
        fprintf(stderr, "SET_MASTER warning: %s\n", strerror(errno));
    }

    struct drm_mode_card_res res;
    memset(&res, 0, sizeof(res));
    if (ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) < 0) {
        die("DRM_IOCTL_MODE_GETRESOURCES count");
    }

    uint32_t *connectors = calloc(res.count_connectors ? res.count_connectors : 1, sizeof(uint32_t));
    uint32_t *encoders = calloc(res.count_encoders ? res.count_encoders : 1, sizeof(uint32_t));
    uint32_t *crtcs = calloc(res.count_crtcs ? res.count_crtcs : 1, sizeof(uint32_t));
    if (!connectors || !encoders || !crtcs) {
        die("calloc DRM resources");
    }
    res.connector_id_ptr = (uint64_t)(uintptr_t)connectors;
    res.encoder_id_ptr = (uint64_t)(uintptr_t)encoders;
    res.crtc_id_ptr = (uint64_t)(uintptr_t)crtcs;
    if (ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) < 0) {
        die("DRM_IOCTL_MODE_GETRESOURCES ids");
    }

    struct drm_mode_get_connector conn;
    struct drm_mode_modeinfo *modes = NULL;
    uint32_t *conn_encoders = NULL;
    uint32_t *props = NULL;
    uint64_t *prop_values = NULL;
    int found = 0;

    for (uint32_t i = 0; i < res.count_connectors && !found; ++i) {
        memset(&conn, 0, sizeof(conn));
        conn.connector_id = connectors[i];
        if (ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) < 0) {
            continue;
        }
        if (conn.connector_type != DRM_MODE_CONNECTOR_DSI || conn.connection != 1 || conn.count_modes == 0) {
            continue;
        }

        uint32_t count_modes = conn.count_modes;
        uint32_t count_encoders = conn.count_encoders;
        uint32_t count_props = conn.count_props;
        modes = calloc(count_modes, sizeof(*modes));
        conn_encoders = calloc(count_encoders ? count_encoders : 1, sizeof(uint32_t));
        props = calloc(count_props ? count_props : 1, sizeof(uint32_t));
        prop_values = calloc(count_props ? count_props : 1, sizeof(uint64_t));
        if (!modes || !conn_encoders || !props || !prop_values) {
            die("calloc connector arrays");
        }

        memset(&conn, 0, sizeof(conn));
        conn.connector_id = connectors[i];
        conn.count_modes = count_modes;
        conn.count_encoders = count_encoders;
        conn.count_props = count_props;
        conn.modes_ptr = (uint64_t)(uintptr_t)modes;
        conn.encoders_ptr = (uint64_t)(uintptr_t)conn_encoders;
        conn.props_ptr = (uint64_t)(uintptr_t)props;
        conn.prop_values_ptr = (uint64_t)(uintptr_t)prop_values;
        if (ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) < 0) {
            die("DRM_IOCTL_MODE_GETCONNECTOR arrays");
        }
        found = 1;
    }

    if (!found) {
        fprintf(stderr, "no connected DSI connector found\n");
        return 2;
    }

    struct drm_mode_modeinfo mode = modes[0];
    for (uint32_t i = 0; i < conn.count_modes; ++i) {
        if ((int)modes[i].hdisplay == target_width && (int)modes[i].vdisplay == target_height) {
            mode = modes[i];
            break;
        }
    }
    target_width = (int)mode.hdisplay;
    target_height = (int)mode.vdisplay;

    uint32_t encoder_id = conn.encoder_id;
    if (!encoder_id && conn.count_encoders > 0) {
        encoder_id = conn_encoders[0];
    }
    struct drm_mode_get_encoder enc;
    memset(&enc, 0, sizeof(enc));
    enc.encoder_id = encoder_id;
    if (ioctl(fd, DRM_IOCTL_MODE_GETENCODER, &enc) < 0) {
        die("DRM_IOCTL_MODE_GETENCODER");
    }

    uint32_t crtc_id = enc.crtc_id;
    if (!crtc_id) {
        for (uint32_t i = 0; i < res.count_crtcs; ++i) {
            if (enc.possible_crtcs & (1u << i)) {
                crtc_id = crtcs[i];
                break;
            }
        }
    }
    if (!crtc_id && res.count_crtcs > 0) {
        crtc_id = crtcs[0];
    }
    if (!crtc_id) {
        fprintf(stderr, "no usable CRTC found\n");
        return 3;
    }

    struct drm_mode_create_dumb creq;
    memset(&creq, 0, sizeof(creq));
    creq.width = (uint32_t)target_width;
    creq.height = (uint32_t)target_height;
    creq.bpp = 32;
    if (ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq) < 0) {
        die("DRM_IOCTL_MODE_CREATE_DUMB");
    }

    struct drm_mode_fb_cmd2 fb;
    memset(&fb, 0, sizeof(fb));
    fb.width = creq.width;
    fb.height = creq.height;
    fb.pixel_format = DRM_FORMAT_XRGB8888;
    fb.handles[0] = creq.handle;
    fb.pitches[0] = creq.pitch;
    fb.offsets[0] = 0;
    if (ioctl(fd, DRM_IOCTL_MODE_ADDFB2, &fb) < 0) {
        die("DRM_IOCTL_MODE_ADDFB2");
    }

    struct drm_mode_map_dumb mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.handle = creq.handle;
    if (ioctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mreq) < 0) {
        die("DRM_IOCTL_MODE_MAP_DUMB");
    }

    unsigned char *map = mmap(NULL, creq.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mreq.offset);
    if (map == MAP_FAILED) {
        die("mmap dumb buffer");
    }
    memset(map, 0, (size_t)creq.size);

    struct drm_mode_crtc crtc;
    memset(&crtc, 0, sizeof(crtc));
    crtc.crtc_id = crtc_id;
    crtc.fb_id = fb.fb_id;
    crtc.set_connectors_ptr = (uint64_t)(uintptr_t)&conn.connector_id;
    crtc.count_connectors = 1;
    crtc.mode = mode;
    crtc.mode_valid = 1;
    if (ioctl(fd, DRM_IOCTL_MODE_SETCRTC, &crtc) < 0) {
        die("DRM_IOCTL_MODE_SETCRTC");
    }

    fprintf(stderr, "KMS display ready: %s connector=%u crtc=%u fb=%u %dx%d pitch=%u\n",
            device, conn.connector_id, crtc_id, fb.fb_id, target_width, target_height, creq.pitch);

    size_t frame_bytes = (size_t)target_width * (size_t)target_height * 4u;
    unsigned char *frame = malloc(frame_bytes);
    if (!frame) {
        die("malloc frame");
    }
    while (1) {
        int r = read_full(STDIN_FILENO, frame, frame_bytes);
        if (r == 0) {
            fprintf(stderr, "KMS stdin EOF\n");
            break;
        }
        if (r < 0) {
            fprintf(stderr, "short read or read error\n");
            break;
        }
        if (creq.pitch == (uint32_t)target_width * 4u) {
            memcpy(map, frame, frame_bytes);
        } else {
            for (int y = 0; y < target_height; ++y) {
                memcpy(map + (size_t)y * creq.pitch, frame + (size_t)y * target_width * 4u, (size_t)target_width * 4u);
            }
        }
        mark_framebuffer_dirty(fd, fb.fb_id, target_width, target_height);
        static unsigned long long frame_count = 0;
        frame_count++;
        if ((frame_count % 30u) == 0u) {
            fprintf(stderr, "KMS frames=%llu\n", frame_count);
            fflush(stderr);
        }
    }
    fprintf(stderr, "KMS display exit\n");
    return 0;
}
