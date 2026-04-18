"use client";

import { useState, useRef, useCallback } from "react";
import { Upload, FileVideo, Loader2, X } from "lucide-react";

const ACCEPTED_TYPES = ["video/mp4", "video/quicktime", "video/webm", "video/x-msvideo"];
const ACCEPTED_EXTENSIONS = ".mp4,.mov,.webm";

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

interface UploadDropzoneProps {
  onUpload: (file: File) => void;
  isUploading: boolean;
  error: string | null;
}

export function UploadDropzone({ onUpload, isUploading, error }: UploadDropzoneProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback((file: File) => {
    if (!ACCEPTED_TYPES.includes(file.type) && !file.name.match(/\.(mp4|mov|webm)$/i)) {
      return;
    }
    setSelectedFile(file);
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setIsDragOver(false);
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const handleDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
  }, []);

  const handleInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const handleUpload = useCallback(() => {
    if (selectedFile) {
      onUpload(selectedFile);
    }
  }, [selectedFile, onUpload]);

  const clearFile = useCallback(() => {
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }, []);

  return (
    <div className="w-full max-w-lg">
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => !selectedFile && fileInputRef.current?.click()}
        className={`
          relative flex cursor-pointer flex-col items-center justify-center
          rounded-xl border-2 border-dashed p-10 transition-all duration-200
          ${
            isDragOver
              ? "border-[var(--color-accent)] bg-[var(--color-accent)]/5"
              : selectedFile
                ? "border-[var(--color-border)] bg-[var(--color-surface)]"
                : "border-[var(--color-border)] bg-[var(--color-surface)] hover:border-[var(--color-accent)]/50 hover:bg-[var(--color-surface-hover)]"
          }
        `}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS}
          onChange={handleInputChange}
          className="hidden"
        />

        {selectedFile ? (
          <div className="flex w-full flex-col items-center">
            <FileVideo className="h-10 w-10 text-[var(--color-accent)]" />
            <div className="mt-4 flex items-center gap-2">
              <p className="text-sm font-medium">{selectedFile.name}</p>
              {!isUploading && (
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    clearFile();
                  }}
                  className="rounded p-0.5 text-[var(--color-text-secondary)] transition-colors hover:text-[var(--color-text-primary)]"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>
            <p className="mt-1 text-sm text-[var(--color-text-secondary)]">
              {formatFileSize(selectedFile.size)}
            </p>
          </div>
        ) : (
          <>
            <Upload className="h-10 w-10 text-[var(--color-text-secondary)]" />
            <p className="mt-4 text-sm font-medium">
              Drop a video here, or click to browse
            </p>
            <p className="mt-1.5 text-xs text-[var(--color-text-secondary)]">
              MP4, MOV, or WebM
            </p>
          </>
        )}
      </div>

      {selectedFile && (
        <button
          onClick={handleUpload}
          disabled={isUploading}
          className={`
            mt-4 flex w-full items-center justify-center gap-2 rounded-lg px-6 py-3
            text-sm font-medium text-white transition-colors
            ${
              isUploading
                ? "cursor-not-allowed bg-[var(--color-accent)]/60"
                : "bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)]"
            }
          `}
        >
          {isUploading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Uploading...
            </>
          ) : (
            <>
              <Upload className="h-4 w-4" />
              Upload and process
            </>
          )}
        </button>
      )}

      {error && (
        <div className="mt-4 rounded-lg border border-[var(--color-error)]/30 bg-[var(--color-error)]/10 px-4 py-3">
          <p className="text-sm text-[var(--color-error)]">{error}</p>
        </div>
      )}
    </div>
  );
}
