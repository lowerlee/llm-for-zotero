import { encodeBytesBase64 } from "../../../agent/model/shared";

type AnnotationItem = {
  libraryID?: number;
  deleted?: boolean;
  annotationType?: string;
  annotationPageLabel?: string;
  annotationPosition?: string;
  annotationComment?: string;
  saveTx?: () => Promise<unknown>;
};

type AnnotationsApi = {
  hasCacheImage?: (item: AnnotationItem) => Promise<boolean>;
  getCacheImagePath?: (item: AnnotationItem) => string;
};

/** A box (Zotero "image") annotation and the picture Zotero rendered for it. */
export type InlineAskAreaImage = {
  annotationKey: string;
  readerItemId: number;
  pageIndex: number | null;
  pageLabel: string;
  imageDataUrl: string;
};

export type InlineAskAreaImageRead =
  | { ok: true; image: InlineAskAreaImage }
  | {
      ok: false;
      reason: "not_found" | "not_image" | "no_cache" | "unreadable";
    };

function findAnnotation(
  readerItemId: number,
  annotationKey: string,
): AnnotationItem | null {
  const attachment = Zotero.Items.get(readerItemId);
  if (!attachment) return null;
  const item = Zotero.Items.getByLibraryAndKey(
    attachment.libraryID,
    annotationKey,
  ) as unknown as AnnotationItem | false;
  return item || null;
}

export function isAreaAnnotation(
  readerItemId: number,
  annotationKey: string,
): boolean {
  return (
    findAnnotation(readerItemId, annotationKey)?.annotationType === "image"
  );
}

function readPageIndex(annotation: AnnotationItem): number | null {
  try {
    const position = JSON.parse(annotation.annotationPosition || "") as {
      pageIndex?: unknown;
    };
    return typeof position.pageIndex === "number" ? position.pageIndex : null;
  } catch {
    return null;
  }
}

/** Zotero's cached picture of a box annotation, as a PNG data URL. */
export async function readInlineAskAreaImage(
  readerItemId: number,
  annotationKey: string,
): Promise<InlineAskAreaImageRead> {
  const annotation = findAnnotation(readerItemId, annotationKey);
  if (!annotation) return { ok: false, reason: "not_found" };
  if (annotation.annotationType !== "image")
    return { ok: false, reason: "not_image" };
  const annotations = Zotero.Annotations as unknown as AnnotationsApi;
  if (!(await annotations.hasCacheImage?.(annotation)))
    return { ok: false, reason: "no_cache" };
  const path = annotations.getCacheImagePath?.(annotation);
  if (!path) return { ok: false, reason: "no_cache" };
  try {
    const bytes = await IOUtils.read(path);
    return {
      ok: true,
      image: {
        annotationKey,
        readerItemId,
        pageIndex: readPageIndex(annotation),
        pageLabel: annotation.annotationPageLabel || "",
        imageDataUrl: `data:image/png;base64,${encodeBytesBase64(bytes)}`,
      },
    };
  } catch {
    return { ok: false, reason: "unreadable" };
  }
}

export type InlineAskAreaCommentResult =
  | { ok: true }
  | { ok: false; reason: "not_found" | "trashed" | "read_only" | "unsaved" };

/** Writes `comment` as the box annotation's comment, replacing any other. */
export async function saveInlineAskAreaComment(
  readerItemId: number,
  annotationKey: string,
  comment: string,
): Promise<InlineAskAreaCommentResult> {
  const annotation = findAnnotation(readerItemId, annotationKey);
  if (!annotation?.saveTx) return { ok: false, reason: "not_found" };
  if (annotation.deleted) return { ok: false, reason: "trashed" };
  const editable = Boolean(
    annotation.libraryID && Zotero.Libraries.isEditable(annotation.libraryID),
  );
  if (!editable) return { ok: false, reason: "read_only" };
  annotation.annotationComment = comment;
  try {
    await annotation.saveTx();
  } catch {
    return { ok: false, reason: "unsaved" };
  }
  return { ok: true };
}
