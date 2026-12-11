export function ScanFrame({ className = "", scanning = false, style }) {
  return (
    <div className={`scan-frame ${className}`} style={style} aria-hidden="true">
      <i /><i /><i /><i />
      {scanning && <span className="scan-beam" />}
    </div>
  );
}
