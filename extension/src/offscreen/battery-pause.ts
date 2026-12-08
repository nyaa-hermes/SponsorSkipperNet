import { BATTERY_PAUSE_MESSAGE, type BatteryPauseChanged } from "../shared/messages";
import { IS_FIREFOX } from "../shared/platform";

interface BatteryStatus extends EventTarget {
  readonly charging: boolean;
}

let batteryStatus: Promise<BatteryStatus | null> | undefined;
let monitoredBattery: BatteryStatus | null = null;
let batteryWork = new AbortController();

async function readBatteryStatus(): Promise<BatteryStatus | null> {
  const batteryNavigator = navigator as Navigator & {
    getBattery?: () => Promise<BatteryStatus>;
  };
  return (await batteryNavigator.getBattery?.()) ?? null;
}

function updateBatteryPause(): Promise<unknown> {
  const paused = monitoredBattery?.charging === false;
  if (paused) {
    batteryWork.abort(new Error(BATTERY_PAUSE_MESSAGE));
  } else if (batteryWork.signal.aborted) {
    batteryWork = new AbortController();
  }
  if (IS_FIREFOX) {
    // Inference host and background router share one page in Gecko, so a runtime
    // message would never be delivered back to the router. Report state directly.
    return Promise.resolve({ ok: true, paused });
  }
  return chrome.runtime.sendMessage({
    type: "BATTERY_PAUSE_CHANGED",
    paused,
  } satisfies BatteryPauseChanged);
}

function onChargingChange(): void {
  void updateBatteryPause().catch(() => undefined);
}

export async function setBatteryPause(enabled: boolean): Promise<unknown> {
  monitoredBattery?.removeEventListener("chargingchange", onChargingChange);
  monitoredBattery = enabled ? await (batteryStatus ??= readBatteryStatus().catch(() => null)) : null;
  monitoredBattery?.addEventListener("chargingchange", onChargingChange);
  return updateBatteryPause();
}

export function getBatteryWorkSignal(): AbortSignal {
  return batteryWork.signal;
}

export async function checkBatteryPause(signal: AbortSignal): Promise<void> {
  signal.throwIfAborted();
  if (monitoredBattery) {
    // Let chargingchange run between WASM calls without using a throttled background timer.
    await new Promise<void>((resolve) => {
      const { port1, port2 } = new MessageChannel();
      port1.onmessage = () => {
        port1.close();
        port2.close();
        resolve();
      };
      port2.postMessage(null);
    });
    signal.throwIfAborted();
  }
}
