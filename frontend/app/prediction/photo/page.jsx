import { Detection } from "../detection";

export const metadata = { title: "Photo Detection" };

export default function PhotoPage() {
  return <Detection mode="photo" />;
}
