import type { Metadata } from "next";
import { Suspense } from "react";
import { ReviewLoader, ReviewSkeleton } from "@/components/ReviewView";

export const metadata: Metadata = { title: "Review · PR Sentinel" };

export default function ReviewPage({ params }: PageProps<"/reviews/[id]">) {
  // `params` is runtime data (no generateStaticParams): unwrap it under Suspense.
  return (
    <Suspense fallback={<ReviewSkeleton />}>
      <ReviewLoader params={params} />
    </Suspense>
  );
}
