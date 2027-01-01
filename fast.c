// H.264 Main VLD executor. All per-sample math runs in the video decoder.
#include <va/va.h>
#include <va/va_drm.h>
#include <fcntl.h>
#include <stdint.h>
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    int ref0, ref1, a, b, bias, bits, size;
    const unsigned char *data;
} Op;

enum { RING = 12, SURFACES = RING + 2 };

typedef struct {
    int fd, w, h;
    VADisplay d;
    VAConfigID config;
    VAContextID ctx;
    VASurfaceID surf[SURFACES];  // x, y and output pictures
} Engine;

#define CHECK(call) do { VAStatus status = (call); if (status != VA_STATUS_SUCCESS) { \
    fprintf(stderr, "%s: %s\n", #call, vaErrorStr(status)); return -1; } } while(0)

static int open_va(Engine *e, const char *path) {
    e->fd = open(path, O_RDWR | O_CLOEXEC);
    if (e->fd < 0) { perror(path); return -1; }
    e->d = vaGetDisplayDRM(e->fd);
    if (!e->d) return -1;
    int major, minor;
    CHECK(vaInitialize(e->d, &major, &minor));
    VAConfigAttrib attr = {VAConfigAttribRTFormat, VA_RT_FORMAT_YUV420};
    CHECK(vaCreateConfig(e->d, VAProfileH264Main, VAEntrypointVLD, &attr, 1, &e->config));
    CHECK(vaCreateSurfaces(e->d, VA_RT_FORMAT_YUV420, e->w, e->h, e->surf, SURFACES, NULL, 0));
    CHECK(vaCreateContext(e->d, e->config, e->w, e->h, VA_PROGRESSIVE, e->surf, SURFACES, &e->ctx));
    return 0;
}

void release(Engine *e) {
    if (!e) return;
    if (e->d) {
        if (e->ctx != VA_INVALID_ID) vaDestroyContext(e->d, e->ctx);
        if (e->surf[0] != VA_INVALID_ID) vaDestroySurfaces(e->d, e->surf, SURFACES);
        if (e->config != VA_INVALID_ID) vaDestroyConfig(e->d, e->config);
        vaTerminate(e->d);
    }
    if (e->fd >= 0) close(e->fd);
    free(e);
}

Engine *create(const char *path, int side) {
    if (side != 256 && side != 512 && side != 1024) return NULL;
    Engine *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->w=e->h=2 * side;
    e->config=e->ctx=e->surf[0]=VA_INVALID_ID;
    if (open_va(e, path)) { release(e); return NULL; }
    return e;
}

static VAPictureH264 picture(Engine *e, int i) {
    if (i < 0) return (VAPictureH264){.picture_id=VA_INVALID_ID, .flags=VA_PICTURE_H264_INVALID};
    return (VAPictureH264){.picture_id=e->surf[i<2 ? i : 2+(i-2)%RING],
        .frame_idx=i, .flags=VA_PICTURE_H264_SHORT_TERM_REFERENCE,
        .TopFieldOrderCnt=2*i,.BottomFieldOrderCnt=2*i};
}

// Each pair of planes is mapped to alternate bytes in a row. The first
// four planes occupy even/odd luma rows and the last two occupy UV.
// This loop only converts and interleaves, checking that inputs are bytes.
static int pack_row(uint8_t *dst, const float *a, const float *b, int width) {
    __m256 bad = _mm256_setzero_ps();
    for (int x = 0; x < width; x += 8) {
        __m256 u = _mm256_loadu_ps(a+x), v = _mm256_loadu_ps(b+x);
        __m256i i = _mm256_cvttps_epi32(u), j = _mm256_cvttps_epi32(v);
        __m256i word = _mm256_or_si256(i, _mm256_slli_epi32(j, 8));
        // Test the packed low bytes against both input floats before narrowing.
        __m256i mask = _mm256_set1_epi32(255);
        __m256 au = _mm256_cvtepi32_ps(_mm256_and_si256(i, mask));
        __m256 bv = _mm256_cvtepi32_ps(_mm256_and_si256(j, mask));
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(au, u, _CMP_NEQ_UQ));
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(bv, v, _CMP_NEQ_UQ));
        __m128i bytes = _mm_packus_epi32(_mm256_castsi256_si128(word),
                                         _mm256_extracti128_si256(word, 1));
        _mm_storeu_si128((__m128i *)(dst+2*x), bytes);
    }
    return _mm256_movemask_ps(bad);
}

static void unpack_row(float *a, float *b, const uint8_t *src, int width) {
    for (int x = 0; x < width; x += 8) {
        __m128i bytes = _mm_loadu_si128((const __m128i *)(src+2*x));
        __m256i word = _mm256_cvtepu16_epi32(bytes);
        __m256i low = _mm256_and_si256(word, _mm256_set1_epi32(255));
        _mm256_storeu_ps(a+x, _mm256_cvtepi32_ps(low));
        _mm256_storeu_ps(b+x, _mm256_cvtepi32_ps(_mm256_srli_epi32(word, 8)));
    }
}

static int plane(Engine *e) { return e->w * e->h / 4; }

static int transfer(Engine *e, int index, float *host, int upload) {
    VAImage im;
    CHECK(vaDeriveImage(e->d, picture(e,index).picture_id, &im));
    if (im.format.fourcc != VA_FOURCC_NV12 || im.width < e->w || im.height < e->h) {
        vaDestroyImage(e->d, im.image_id);
        fprintf(stderr, "Expected NV12 planes matching the coded size\n");
        return -1;
    }
    uint8_t *p;
    VAStatus mapped = vaMapBuffer(e->d, im.buf, (void **)&p);
    if (mapped != VA_STATUS_SUCCESS) {
        vaDestroyImage(e->d, im.image_id);
        CHECK(mapped);
    }
    int bad = 0;
    int stride = (upload ? 2 : 1) * plane(e);
    int side = e->w / 2;
    for (int j=0; j<3; j++) {
        int uv = j == 2;
        int pitch = im.pitches[uv];
        uint8_t *gpu = p + im.offsets[uv] + (j == 1 ? pitch : 0);
        float *a = host + 2*j*stride;
        float *b = a + stride;
        for (int y=0; y<side; y++) {
            uint8_t *row = gpu + y * (uv ? pitch : 2*pitch);
            if (upload) bad |= pack_row(row, a+side*y, b+side*y, side);
            else unpack_row(a+side*y, b+side*y, row, side);
        }
    }
    VAStatus unmapped = vaUnmapBuffer(e->d, im.buf);
    CHECK(vaDestroyImage(e->d, im.image_id));
    CHECK(unmapped);
    return bad ? -2 : 0;
}

int load_input(Engine *e, float *in) {
    int status = transfer(e,0,in,1);
    return status ? status : transfer(e,1,in+plane(e),1);
}

int read_output(Engine *e, int n, float *out) {
    return transfer(e, n+1, out, 0);
}

static int submit(Engine *e, int i, const Op *op) {
    VAPictureParameterBufferH264 pp = {0};
    pp.CurrPic = picture(e,i);
    for (int j=0; j<16; j++) pp.ReferenceFrames[j] = picture(e,j<3 ? i-j-1 : -1);
    pp.picture_width_in_mbs_minus1 = e->w/16-1;
    pp.picture_height_in_mbs_minus1 = e->h/16-1;
    pp.num_ref_frames = 3;
    pp.seq_fields.bits.chroma_format_idc = 1;
    pp.seq_fields.bits.frame_mbs_only_flag = 1;
    pp.seq_fields.bits.direct_8x8_inference_flag = 1;
    pp.seq_fields.bits.log2_max_frame_num_minus4 = 4;
    pp.seq_fields.bits.pic_order_cnt_type = 2;
    pp.pic_fields.bits.weighted_bipred_idc = 1;
    pp.pic_fields.bits.deblocking_filter_control_present_flag = 1;
    pp.pic_fields.bits.reference_pic_flag = 1;
    pp.frame_num = i;
    VAIQMatrixBufferH264 iq = {0};
    memset(iq.ScalingList4x4,16,sizeof(iq.ScalingList4x4));
    memset(iq.ScalingList8x8,16,sizeof(iq.ScalingList8x8));
    VASliceParameterBufferH264 sp = {0};
    sp.slice_data_size=op->size;
    sp.slice_data_bit_offset=op->bits;
    sp.slice_type=i<2 ? 2 : 1;
    sp.direct_spatial_mv_pred_flag = i >= 2;
    sp.disable_deblocking_filter_idc=1;
    for (int j=0; j<32; j++) sp.RefPicList0[j]=sp.RefPicList1[j]=picture(e,-1);
    sp.RefPicList0[0]=picture(e,op->ref0);
    sp.RefPicList1[0]=picture(e,op->ref1);
    sp.luma_weight_l0_flag=sp.luma_weight_l1_flag=1;
    sp.chroma_weight_l0_flag=sp.chroma_weight_l1_flag=1;
    sp.luma_weight_l0[0]=2*op->a;
    sp.luma_weight_l1[0]=2*op->b;
    sp.luma_offset_l0[0]=sp.luma_offset_l1[0]=op->bias;
    for (int j=0;j<2;j++) {
        sp.chroma_weight_l0[0][j]=2*op->a;
        sp.chroma_weight_l1[0][j]=2*op->b;
        sp.chroma_offset_l0[0][j]=sp.chroma_offset_l1[0][j]=op->bias;
    }

    VABufferID b[4];
    CHECK(vaBeginPicture(e->d,e->ctx,pp.CurrPic.picture_id));
    CHECK(vaCreateBuffer(e->d,e->ctx,VAPictureParameterBufferType,sizeof(pp),1,&pp,&b[0]));
    CHECK(vaCreateBuffer(e->d,e->ctx,VAIQMatrixBufferType,sizeof(iq),1,&iq,&b[1]));
    CHECK(vaCreateBuffer(e->d,e->ctx,VASliceParameterBufferType,sizeof(sp),1,&sp,&b[2]));
    CHECK(vaCreateBuffer(e->d,e->ctx,VASliceDataBufferType,op->size,1,(void*)op->data,&b[3]));
    CHECK(vaRenderPicture(e->d,e->ctx,b,4));
    CHECK(vaEndPicture(e->d,e->ctx));
    for (int j=0;j<4;j++) CHECK(vaDestroyBuffer(e->d,b[j]));
    return 0;
}

int prime(Engine *e, const Op *ops) {
    for(int i=0;i<2;i++) {
        if (submit(e,i,&ops[i])) return -1;
        CHECK(vaSyncSurface(e->d,picture(e,i).picture_id));
    }
    return 0;
}

int execute(Engine *e, const Op *ops, int n, float *trace) {
    for (int i=0; i<n; i++) {
        // Retire completed pictures in order before recycling the surfaces.
        if (!trace && i >= RING)
            CHECK(vaSyncSurface(e->d,picture(e,i+2-RING).picture_id));
        if (submit(e,i+2,&ops[i])) return -1;
        if (trace) {
            CHECK(vaSyncSurface(e->d,picture(e,i+2).picture_id));
            if (transfer(e,i+2,trace+6*plane(e)*i,0)) return -1;
        }
    }
    if (!trace) {
        for (int i=n>RING ? n-RING : 0; i<n; i++)
            CHECK(vaSyncSurface(e->d,picture(e,i+2).picture_id));
    }
    return 0;
}
