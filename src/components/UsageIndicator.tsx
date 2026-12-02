import { useEffect, useState } from "react";
import { appUsage, diskSpace, formatBytes } from "../api";
import { formatNumber, t } from "../i18n";
import { useProject } from "../shell/project";

type Usage = Awaited<ReturnType<typeof appUsage>>;

/** What frds itself uses of the computer, and free disk space, as chosen in
 * Settings ▸ Appearance. Nothing is measured that is not shown. */
export default function UsageIndicator() {
  const { settings, scope } = useProject();
  const { statusCpu, statusMemory, statusDiskIo, statusDiskFree } = settings;
  const [usage, setUsage] = useState<Usage | null>(null);
  const [disk, setDisk] = useState<{ available: number; total: number } | null>(null);

  const sampling = statusCpu || statusMemory || statusDiskIo;
  useEffect(() => {
    if (!sampling) return setUsage(null);
    let live = true;
    const sample = () => appUsage().then((u) => live && setUsage(u)).catch(() => {});
    sample();
    const timer = setInterval(sample, 2000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [sampling]);

  useEffect(() => {
    if (!statusDiskFree) return setDisk(null);
    const refresh = () => diskSpace().then(setDisk).catch(() => setDisk(null));
    refresh();
    const timer = setInterval(refresh, 15000);
    return () => clearInterval(timer);
  }, [statusDiskFree, scope]);

  const rate = (n: number) => t("app.usage.rate", formatBytes(n));
  return (
    <span className="usage muted" title={t("app.usage.hint")}>
      {usage && statusCpu && (
        <span>{t("app.usage.cpu", formatNumber(usage.cpu, { maximumFractionDigits: usage.cpu < 10 ? 1 : 0 }))}</span>
      )}
      {usage && statusMemory && <span>{t("app.usage.memory", formatBytes(usage.memory))}</span>}
      {usage && statusDiskIo && <span>{t("app.usage.io", rate(usage.read), rate(usage.written))}</span>}
      {disk && statusDiskFree && (
        <span title={t("app.jobs.diskHint", formatBytes(disk.available), formatBytes(disk.total))}>
          {t("app.jobs.free", formatBytes(disk.available))}
        </span>
      )}
    </span>
  );
}
