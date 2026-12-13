import registry from "../../../data_engineering/dataset_registry.json";

export const registryMeta = {
  version: registry.registry_version,
  phase: registry.phase,
  verificationDate: registry.verification_date,
  policy: registry.policy,
  statusVocabulary: registry.status_vocabulary,
  inspection: registry.phase_2_5_inspection,
};

export const datasets = registry.datasets.map((dataset) => ({
  ...dataset,
  modality: dataset.modality || [],
  localPaths: dataset.local_availability?.paths || [],
  licence: dataset.licence || {},
  access: dataset.access || {},
  localAvailability: dataset.local_availability || {},
  researchUse: dataset.research_use || {},
  officialSources: dataset.official_sources || [],
  requiredMetadata: dataset.required_metadata || [],
  splitRoles: dataset.split_roles || [],
  recommendedGroupPolicy: dataset.recommended_group_policy || "",
}));

export const datasetStatusCounts = datasets.reduce((counts, dataset) => {
  const status = dataset.localAvailability.status || "UNKNOWN";
  counts[status] = (counts[status] || 0) + 1;
  return counts;
}, {});

export const dfdcPreview =
  datasets.find((dataset) => dataset.id === "dfdc-preview") || null;

export const blockedDatasets = datasets.filter(
  (dataset) =>
    dataset.researchUse.allowed === false ||
    dataset.localAvailability.status !== "PRESENT",
);

export { registry };
