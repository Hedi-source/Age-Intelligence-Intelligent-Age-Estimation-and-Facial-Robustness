import { Detection } from "../detection";

export const metadata = { title: "Live Camera Detection" };

export default function CameraPage() {
  return <Detection mode="camera" />;
}
