import { ReactNode, useEffect, useState } from "react";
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
    let live = true;
    const refresh = () =>
      diskSpace()
        .then((d) => live && setDisk(d))
        .catch(() => live && setDisk(null));
    refresh();
    const timer = setInterval(refresh, 15000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [statusDiskFree, scope]);

  const items: [string, ReactNode][] = [];
  if (usage && statusCpu) items.push(["cpu", <>{t("app.usage.cpu")} <Value width={4}>{`${Math.round(usage.cpu)}%`}</Value></>]);
  if (usage && statusMemory) items.push(["memory", <>{t("app.usage.memory")} <Value>{size(usage.memory)}</Value></>]);
  if (usage && statusDiskIo)
    items.push([
      "io",
      <>
        {t("app.usage.read")} <Value>{`${size(usage.read)}/s`}</Value> {t("app.usage.write")} <Value>{`${size(usage.written)}/s`}</Value>
      </>,
    ]);
  if (disk && statusDiskFree)
    items.push(["free", <span title={t("app.jobs.diskHint", formatBytes(disk.available), formatBytes(disk.total))}>{t("app.usage.free")} <Value>{size(disk.available)}</Value></span>]);
  if (!items.length) return null;
  return (
    <span className="usage muted" title={t("app.usage.hint")}>
      {items.map(([key, item], i) => (
        <span key={key}>
          {i > 0 && <span className="usage-sep">|</span>}
          {item}
        </span>
      ))}
    </span>
  );
}

/** A number in a slot of fixed width, so the status bar does not shift. */
function Value({ children, width = 10 }: { children: string; width?: number }) {
  return (
    <span className="usage-value" style={{ minWidth: `${width}ch` }}>
      {children}
    </span>
  );
}

/** Bytes in KB, MB, GB or TB, always with one decimal. */
function size(n: number): string {
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024;
  let u = 0;
  while (v >= 1000 && u < units.length - 1) {
    v /= 1024;
    u++;
  }
  return `${formatNumber(v, { minimumFractionDigits: 1, maximumFractionDigits: 1 })} ${units[u]}`;
}
