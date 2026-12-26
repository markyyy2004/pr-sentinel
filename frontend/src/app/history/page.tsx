import type { Metadata } from "next";
import { Suspense } from "react";
import { HistoryDashboard } from "@/components/HistoryDashboard";
import { Skeleton } from "@/components/ui";

export const metadata: Metadata = { title: "History & Stats · PR Sentinel" };

export default function HistoryPage() {
  // useSearchParams (pagination) must sit under Suspense with cacheComponents.
  return (
    <Suspense fallback={<Skeleton className="h-96 w-full" />}>
      <HistoryDashboard />
    </Suspense>
  );
}
