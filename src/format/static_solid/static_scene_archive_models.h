#pragma once

#include <optional>
#include <string>
#include <vector>

#include "engine/physics/dynamics/hms_item.h"
#include "engine/resources/static_solid_asset.h"
class CGameCtnBlockInfo;
class CSceneMobil;
class InstalledPackAssetRepository;
class StaticSolidArchiveReferenceCatalog;
struct CGameCtnReplayStaticSolidDescriptorDependencyQueue;

enum class CatalogArchiveStaticModelUsage {
    SceneModel,
    DependencyOnly,
};

class CGameCtnReplayArchiveStaticModel {
public:
    const GmIso4 &WorldIso() const;
    const std::optional<CHmsItem::Properties> &ItemProperties() const;
    void BindPrototype(StaticSolidPrototype prototype);
    const StaticSolidPrototype &Prototype() const;

private:
    friend struct StaticSceneArchiveModelRecord;

    GmIso4 worldIso_{};
    std::optional<CHmsItem::Properties> itemProperties_;
    StaticSolidPrototype prototype_;
};

struct StaticSceneArchiveModelSource {
    std::string selectedDescriptorPath;
    std::string sceneObjectId;
    // Whether it is an object of the decoration's scene.
    bool sceneObject = false;
    std::optional<u32> treeNodeIndex;

    bool IsWarp() const;
};

struct StaticSceneArchiveModelRecord {
    StaticSceneArchiveModelSource source;
    CGameCtnReplayArchiveStaticModel model;
    bool dependencyOnly = false;

    int ConfigureFromBlockInfoMobil(const char *blockName,
                                    CGameCtnBlockInfo *blockInfo,
                                    CSceneMobil *mobil,
                                    const StaticSolidArchiveReferenceCatalog
                                            &references);
    int ConfigureFromSceneObject(const float sceneIso[12],
                                 u32 treeNodeIndex,
                                 const char *sceneObjectId,
                                 const char *selectedDescriptorPath,
                                 const CHmsItem::Properties *itemProperties);
};

class CGameCtnReplayArchiveStaticModelCollection {
public:
    u32 Count() const;

    template<typename Visitor>
    int ForEachModel(Visitor visitor) const {
        for (const StaticSceneArchiveModelRecord &record : records) {
            if (!visitor(record.model)) {
                return 0;
            }
        }
        return 1;
    }

    template<typename Visitor>
    int ForEachRecord(Visitor visitor) const {
        for (const StaticSceneArchiveModelRecord &record : records) {
            if (!visitor(record)) {
                return 0;
            }
        }
        return 1;
    }

    template<typename Visitor>
    int ForEachMutableRecord(Visitor visitor) {
        for (StaticSceneArchiveModelRecord &record : records) {
            if (!visitor(record)) {
                return 0;
            }
        }
        return 1;
    }

    int AppendDecodedSceneObject(const StaticSceneArchiveModelRecord &record);
    int AppendIfDescriptorMissing(const StaticSceneArchiveModelRecord &record);
    int ContributeStaticSolidDescriptorDependencies(
            CGameCtnReplayStaticSolidDescriptorDependencyQueue &queue) const;
    int ResizePrefix(u32 count);
    void Free();

private:
    bool HasDescriptor(const char *selectedDescriptorPath) const;
    int Append(const StaticSceneArchiveModelRecord &record);

    std::vector<StaticSceneArchiveModelRecord> records;
};

bool LoadCatalogArchiveStaticModels(
        InstalledPackAssetRepository &assets,
        CGameCtnReplayArchiveStaticModelCollection &archiveModels,
        CatalogArchiveStaticModelUsage usage);
