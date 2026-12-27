#include "format/static_solid/static_solid_archive_visual_provider_reader.h"
#include "format/static_solid/static_scene_archive_loader.h"
#include "format/static_solid/static_solid_archive_byte_stream.h"
#include "format/static_solid/static_solid_archive_class_info.h"
#include "format/static_solid/static_solid_archive_decode_progress.h"
#include "format/static_solid/static_solid_archive_feedback.h"
#include "format/static_solid/static_solid_archive_visual_provider_state.h"
#include "format/static_solid/static_solid_archive_node_ref_reader.h"
#include "engine/rendering/plug_vertex_declaration.h"
#include "format/archive/tmnf_archive_ids.h"
#include "format/archive/gbx_archive_format.h"
#include <new>
#include <vector>
namespace {

class CPlugVisualTexCoordArchiveStream {
public:
    CPlugVisualTexCoordArchiveStream() = default;
    static int FromArchiveWord(u32 archiveWord,
                               CPlugVisualTexCoordArchiveStream *streamOut);
    u32 BytesPerVertex() const;
    u32 Dimension() const;

private:
    explicit CPlugVisualTexCoordArchiveStream(u32 bytesPerVertex);

    u32 bytesPerVertex = 0u;
};

struct CGameCtnReplayStaticSolidIndexBufferRecords {
    u32 indexCount = 0u;
    CGameCtnReplayStaticSolidArchivePayloadSlice indices =
            CGameCtnReplayStaticSolidArchivePayloadSlice::Empty();
};

int CPlugVisualTexCoordArchiveStream::FromArchiveWord(
        u32 archiveWord,
        CPlugVisualTexCoordArchiveStream *streamOut) {
    if (streamOut == nullptr) {
        return 0;
    }
    switch (archiveWord & 0xffu) {
        case 0u:
            *streamOut = CPlugVisualTexCoordArchiveStream(8u);
            return 1;
        case 1u:
            *streamOut = CPlugVisualTexCoordArchiveStream(12u);
            return 1;
        case 2u:
            *streamOut = CPlugVisualTexCoordArchiveStream(16u);
            return 1;
        default:
            return 0;
    }
}

CPlugVisualTexCoordArchiveStream::CPlugVisualTexCoordArchiveStream(
        u32 newBytesPerVertex)
        : bytesPerVertex(newBytesPerVertex) {}

u32 CPlugVisualTexCoordArchiveStream::BytesPerVertex() const {
    return bytesPerVertex;
}

u32 CPlugVisualTexCoordArchiveStream::Dimension() const {
    return bytesPerVertex / sizeof(float);
}

int ApplyIndexBufferFeedback(
        CGameCtnReplayStaticSolidArchiveByteStream *byteStream,
        CGameCtnReplayStaticSolidArchiveFeedback *feedback) {
    if (byteStream == nullptr || feedback == nullptr) {
        return 0;
    }
    const u32 feedbackClass =
            CGameCtnReplayStaticSolidArchiveClassInfo::FeedbackClassId(
                    TMNF_CLASS_CPlugIndexBuffer);
    return feedbackClass == 0u ||
           byteStream->ApplyFeedbackValue(*feedback, feedbackClass, 1);
}

int ParseIndexBufferArchive(
        CGameCtnReplayStaticSolidArchiveByteStream *byteStream,
        CGameCtnReplayStaticSolidArchiveFeedback *feedback,
        CGameCtnReplayStaticSolidArchiveDecodeProgress *decodeProgress,
        CGameCtnReplayStaticSolidIndexBufferRecords *recordsOut) {
    if (byteStream == nullptr || recordsOut == nullptr ||
        !ApplyIndexBufferFeedback(byteStream, feedback)) {
        return 0;
    }

    CGameCtnReplayStaticSolidIndexBufferRecords last;
    for (;;) {
        u32 chunkId = 0u;
        if (!byteStream->ReadU32(&chunkId)) {
            if (decodeProgress != nullptr) {
                decodeProgress->MarkFailure(TMNF_CLASS_CPlugIndexBuffer,
                                            0u,
                                            byteStream->Offset(),
                                            byteStream->CompressedRead());
            }
            return 0;
        }
        if (chunkId == CMwNodArchiveFacadeSentinel) {
            *recordsOut = last;
            return 1;
        }
        if (chunkId != TMNF_CLASS_CPlugIndexBuffer) {
            return 0;
        }

        u32 ignoredIndexBufferFormat = 0u;
        u32 indexCount = 0u;
        if (!byteStream->ReadU32(&ignoredIndexBufferFormat) ||
            !byteStream->ReadU32(&indexCount) ||
            indexCount > UINT32_MAX / 2u ||
            !byteStream->SkipCounted(indexCount, 2u)) {
            return 0;
        }
        (void)ignoredIndexBufferFormat;
        last.indexCount = indexCount;
        last.indices = CGameCtnReplayStaticSolidArchivePayloadSlice::
                FromRecords(byteStream->Offset() - indexCount * 2u,
                            indexCount,
                            2u);
    }
}

}  // namespace

int StaticSolidArchiveVisualReader::
        ParseVisualGeometryProvider(
                CGameCtnReplayStaticSolidArchiveByteStream *byteStream,
        StaticSolidArchiveVisualState *state,
        StaticSolidArchiveLoadSession *store,
        StaticSolidArchiveId payload,
        ArchiveNodeReference visualNode,
        CGameCtnReplayStaticSolidArchiveNodeRefReader *nodeRefs) {
    if (byteStream == nullptr || state == nullptr) {
        return 0;
    }

    u32 flags = 0u;
    u32 texcoordStreamCount = 0u;
    u32 vertexCount = 0u;
    u32 vertexStreamRefCount = 0u;
    if (!byteStream->ReadU32(&flags) ||
        !byteStream->ReadU32(&texcoordStreamCount) ||
        !byteStream->ReadU32(&vertexCount) ||
        !byteStream->ReadU32(&vertexStreamRefCount) ||
        texcoordStreamCount > 0x100000u ||
        vertexCount > 0x1000000u ||
        vertexStreamRefCount > 16u) {
        return 0;
    }
    CGameCtnReplayStaticSolidArchivePayloadSlice vertices =
            CGameCtnReplayStaticSolidArchivePayloadSlice::Empty();
    std::vector<StaticSolidArchiveVertexStream::TexCoords> streamTexCoords;
    for (u32 i = 0u; i < vertexStreamRefCount; ++i) {
        ArchiveNodeReference node = ArchiveNodeReference::Invalid();
        if (nodeRefs == nullptr || !nodeRefs->ReadNodeRef(&node) ||
            node.IsInvalid()) {
            return 0;
        }
        const auto stream = state->vertexStreams.find(node.Index());
        if (stream == state->vertexStreams.end() ||
            stream->second.vertexCount != vertexCount) {
            return 0;
        }
        if (stream->second.vertices.HasRecords()) {
            vertices = stream->second.vertices;
        }
        streamTexCoords.insert(streamTexCoords.end(),
                               stream->second.texCoords.begin(),
                               stream->second.texCoords.end());
    }
    state->verticesInStream = vertexStreamRefCount != 0u;
    if (state->verticesInStream && vertexCount != 0u &&
        !vertices.HasRecords()) {
        return 0;
    }

    struct ParsedTexCoordStream {
        u32 dimension = 2u;
        CGameCtnReplayStaticSolidArchivePayloadSlice records =
                CGameCtnReplayStaticSolidArchivePayloadSlice::Empty();
    };
    std::vector<ParsedTexCoordStream> texCoordStreams;
    try {
        texCoordStreams.reserve(texcoordStreamCount);
    } catch (const std::bad_alloc &) {
        return 0;
    }
    for (u32 i = 0u; i < texcoordStreamCount; i++) {
        u32 texCoordArchiveWord = 0u;
        if (!byteStream->ReadU32(&texCoordArchiveWord)) {
            return 0;
        }
        CPlugVisualTexCoordArchiveStream texCoordStream;
        if (!CPlugVisualTexCoordArchiveStream::FromArchiveWord(
                    texCoordArchiveWord,
                    &texCoordStream)) {
            return 0;
        }
        const u32 recordOffset = byteStream->Offset();
        if (!byteStream->SkipCounted(vertexCount,
                                     texCoordStream.BytesPerVertex())) {
            return 0;
        }
        try {
            texCoordStreams.push_back({
                    texCoordStream.Dimension(),
                    CGameCtnReplayStaticSolidArchivePayloadSlice::
                            FromRecords(
                                    recordOffset,
                                    vertexCount,
                                    texCoordStream.BytesPerVertex())});
        } catch (const std::bad_alloc &) {
            return 0;
        }
    }
    if ((flags & 7u) != 0u) {
        return 0;
    }

    GmBoxAligned boundingBox;
    if (!byteStream->ReadF32(&boundingBox.center.x) ||
        !byteStream->ReadF32(&boundingBox.center.y) ||
        !byteStream->ReadF32(&boundingBox.center.z) ||
        !byteStream->ReadF32(&boundingBox.halfExtents.x) ||
        !byteStream->ReadF32(&boundingBox.halfExtents.y) ||
        !byteStream->ReadF32(&boundingBox.halfExtents.z)) {
        return 0;
    }

    CGameCtnReplayStaticSolidVisualGeometryDefinition geometry =
            CGameCtnReplayStaticSolidVisualGeometryDefinition::
                    FromArchiveHeader(payload,
                                      visualNode.Index(),
                                      flags,
                                      vertexCount,
                                      boundingBox);
    for (const ParsedTexCoordStream &stream : texCoordStreams) {
        if (!geometry.AppendTexCoordStream(
                    stream.dimension, stream.records)) {
            return 0;
        }
    }
    for (const auto &stream : streamTexCoords) {
        if (!geometry.AppendTexCoordStream(
                    stream.dimension, stream.records)) {
            return 0;
        }
    }
    if (vertices.HasRecords()) {
        if (geometry.FaceRecordStride(false) != vertices.RecordStride()) {
            return 0;
        }
        geometry.BindVertexRecords(vertices);
    }
    if (!state->StartGeometryAndCommit(store, geometry)) {
        return 0;
    }

    u32 bitmapPackCount = 0u;
    if (!byteStream->ReadU32(&bitmapPackCount) ||
        bitmapPackCount > 0x10000000u) {
        return 0;
    }
    return byteStream->SkipCounted(bitmapPackCount, 0x14u);
}

int StaticSolidArchiveVisualReader::
        ParseVertexStream(
                CGameCtnReplayStaticSolidArchiveByteStream *byteStream,
                StaticSolidArchiveVisualState *state,
                ArchiveNodeReference streamNode,
                CGameCtnReplayStaticSolidArchiveNodeRefReader *nodeRefs) {
    constexpr u32 maximumDeclarations = 22u;
    if (byteStream == nullptr || state == nullptr || nodeRefs == nullptr) {
        return 0;
    }
    StaticSolidArchiveVertexStream stream;
    ArchiveNodeReference model = ArchiveNodeReference::Invalid();
    if (!byteStream->ReadU32(&stream.vertexCount) ||
        !byteStream->Skip(4u) ||  // its flags
        !nodeRefs->ReadNodeRef(&model)) {
        return 0;
    }
    if (!model.IsInvalid()) {
        const auto found = state->vertexStreams.find(model.Index());
        if (found == state->vertexStreams.end()) return 0;
        stream = found->second;
        state->vertexStreams[streamNode.Index()] = std::move(stream);
        return 1;
    }
    u32 declarations = 0u;
    if (!byteStream->ReadU32(&declarations) ||
        declarations > maximumDeclarations) {
        return 0;
    }
    constexpr u32 stored = 0xffffffffu;
    constexpr u32 vertexStride = 40u;
    u32 positions = stored;  // the declaration that holds the vertices
    for (u32 i = 0u; i < declarations; ++i) {
        u32 packed = 0u;
        if (!byteStream->ReadU32(&packed)) return 0;
        const u32 use = packed & 0x1ffu;
        const u32 type = (packed >> 9u) & 0x1ffu;
        const u32 stride = (packed >> 18u) & 0x1ffu;
        u32 owner = stored;
        u32 offset = 0u;
        if ((packed & 0x40000000u) != 0u) {
            const auto records = CGameCtnReplayStaticSolidArchivePayloadSlice::
                    FromRecords(byteStream->Offset(),
                                stream.vertexCount,
                                stride);
            if (!byteStream->SkipCounted(stream.vertexCount, stride)) return 0;
            if (use == EPlugVDcl_Position && type == EPlugVDclType_Float3 &&
                stride == vertexStride) {
                positions = i;
                stream.vertices = records;
                continue;
            }
            const u32 dimension = type - EPlugVDclType_Float2 + 2u;
            if (use >= EPlugVDcl_TexCoord0 && use <= EPlugVDcl_TexCoord7 &&
                type >= EPlugVDclType_Float2 && type <= EPlugVDclType_Float4 &&
                stride == dimension * 4u) {
                stream.texCoords.push_back({dimension, records});
                continue;
            }
            return 0;
        }
        if (!byteStream->ReadU16(&owner) || !byteStream->ReadU16(&offset)) {
            return 0;
        }
        // Behind the place in the same record.
        const bool normal = use == EPlugVDcl_Normal &&
                            type == EPlugVDclType_Float3 && offset == 12u;
        const bool color = use == EPlugVDcl_Color0 &&
                           type == EPlugVDclType_Float4 && offset == 24u;
        if (owner != positions || (!normal && !color)) return 0;
    }
    state->vertexStreams[streamNode.Index()] = std::move(stream);
    return 1;
}

int StaticSolidArchiveVisualReader::
        ParseVisual3dFaceStream(
                CGameCtnReplayStaticSolidArchiveByteStream *byteStream,
                StaticSolidArchiveVisualState *state,
                StaticSolidArchiveLoadSession *store,
                u32 classId) {
    if (byteStream == nullptr || state == nullptr || !state->HasActiveGeometry()) {
        return 0;
    }
    CGameCtnReplayStaticSolidVisualGeometryDefinition &geometry =
            state->ActiveGeometry();
    // A sprite never packs its normals.
    const u32 stride = geometry.FaceRecordStride(
            classId == TMNF_CLASS_CPlugVisualSprite);
    const u32 tangentStride = geometry.TangentStride();
    const u32 vertexCount = geometry.VertexCount();
    if (vertexCount > UINT32_MAX / stride) {
        return 0;
    }
    if (!state->verticesInStream) {
        const u32 vertexRecordByteOffset = byteStream->Offset();
        if (!byteStream->SkipCounted(vertexCount, stride)) {
            return 0;
        }
        geometry.BindVertexRecords(
                CGameCtnReplayStaticSolidArchivePayloadSlice::FromRecords(
                        vertexRecordByteOffset,
                        vertexCount,
                        stride));
        if (!state->CommitActiveGeometry(store)) {
            return 0;
        }
    }

    u32 tangentCount = 0u;
    if (!byteStream->ReadU32(&tangentCount)) {
        return 0;
    }
    const u32 tangentOffset = byteStream->Offset();
    if (!byteStream->SkipCounted(tangentCount, tangentStride)) {
        return 0;
    }
    u32 binormalCount = 0u;
    if (!byteStream->ReadU32(&binormalCount)) {
        return 0;
    }
    const u32 binormalOffset = byteStream->Offset();
    if (!byteStream->SkipCounted(binormalCount, tangentStride)) {
        return 0;
    }
    geometry.BindTangents(
            CGameCtnReplayStaticSolidArchivePayloadSlice::FromRecords(
                    tangentOffset, tangentCount, tangentStride),
            CGameCtnReplayStaticSolidArchivePayloadSlice::FromRecords(
                    binormalOffset, binormalCount, tangentStride));
    return state->CommitActiveGeometry(store);
}

int StaticSolidArchiveVisualReader::
        ParseVisualIndexBuffer(
                CGameCtnReplayStaticSolidArchiveByteStream *byteStream,
                CGameCtnReplayStaticSolidArchiveFeedback *feedback,
                CGameCtnReplayStaticSolidArchiveDecodeProgress *decodeProgress,
                StaticSolidArchiveLoadSession *store,
                StaticSolidArchiveVisualState *state) {
    if (byteStream == nullptr || state == nullptr) {
        return 0;
    }
    u32 hasIndexBuffer = 0u;
    if (!byteStream->ReadBool(&hasIndexBuffer)) {
        return 0;
    }
    if (hasIndexBuffer == 0u) {
        state->ActiveGeometry().BindIndexBuffer(
                0u,
                CGameCtnReplayStaticSolidArchivePayloadSlice::Empty());
        return state->CommitActiveGeometry(store);
    }

    CGameCtnReplayStaticSolidIndexBufferRecords indexBuffer;
    if (!ParseIndexBufferArchive(byteStream,
                                 feedback,
                                 decodeProgress,
                                 &indexBuffer)) {
        return 0;
    }
    state->ActiveGeometry().BindIndexBuffer(indexBuffer.indexCount,
                                            indexBuffer.indices);
    return state->CommitActiveGeometry(store);
}
