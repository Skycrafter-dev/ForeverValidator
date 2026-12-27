#include "format/vehicle_tuning/vehicle_tuning_archive.h"
#include "format/vehicle_tuning/archive_decoder.h"
#include "format/vehicle_tuning/curve_definition.h"
#include <new>

namespace {

std::optional<ReplayVehicleTuningDefinition> DecodeSelected(
        const VehicleTuningArchiveDocument &archive) {
    std::vector<VehicleTuningScalarChunk> scalarChunks;
    std::vector<TransmissionArray> transmissionArrays;
    std::vector<VehicleTuningCurveRecord> curves;
    if (ReadVehicleTuningScalars(archive, scalarChunks) != 0 ||
        ReadVehicleTransmissionArrays(archive, transmissionArrays) != 0 ||
        ReadVehicleTuningCurves(archive, curves) != 0) {
        return std::nullopt;
    }

    ReplayVehicleTuningDefinition definition;
    if (ApplyVehicleTuningScalars(scalarChunks, definition) != 0 ||
        ApplyVehicleTransmissionArrays(transmissionArrays, definition) != 0 ||
        ApplyVehicleTuningCurves(curves, definition) != 0) {
        return std::nullopt;
    }
    return definition;
}

}  // namespace

std::optional<ReplayVehicleTuningDefinition> VehicleTuningArchive::Decode(
        const std::vector<std::uint8_t> &bytes) {
    try {
        VehicleTuningArchiveDocument archive;
        if (archive.Load(bytes) != 0) {
            return std::nullopt;
        }
        return DecodeSelected(archive);
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
}

std::optional<VehicleTuningSet> VehicleTuningArchive::DecodeAll(
        const std::vector<std::uint8_t> &bytes) {
    try {
        VehicleTuningArchiveDocument archive;
        if (archive.Load(bytes) != 0) {
            return std::nullopt;
        }
        VehicleTuningSet set;
        set.active = archive.ActiveIndex();
        std::uint32_t index = 0u;
        for (std::string &name : archive.Names()) {
            if (archive.Select(index++) != 0) {
                return std::nullopt;
            }
            std::optional<ReplayVehicleTuningDefinition> tuning =
                    DecodeSelected(archive);
            if (!tuning.has_value()) {
                return std::nullopt;
            }
            set.tunings.push_back({std::move(name), std::move(*tuning)});
        }
        return set;
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
}
