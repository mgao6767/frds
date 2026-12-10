; "Open with frds" on a folder, and on the empty space inside one, in
; Explorer's context menu (Windows 11: under "Show more options"). The
; folder opens as a project, as when passed on the command line.
!define FOLDERMENU "Software\Classes\Directory\shell\${PRODUCTNAME}"
!define BACKMENU "Software\Classes\Directory\Background\shell\${PRODUCTNAME}"

!macro NSIS_HOOK_POSTINSTALL
  WriteRegStr SHCTX "${FOLDERMENU}" "" "Open with ${PRODUCTNAME}"
  WriteRegStr SHCTX "${FOLDERMENU}" "Icon" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\""
  WriteRegStr SHCTX "${FOLDERMENU}\command" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\" $\"%1$\""
  WriteRegStr SHCTX "${BACKMENU}" "" "Open with ${PRODUCTNAME}"
  WriteRegStr SHCTX "${BACKMENU}" "Icon" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\""
  WriteRegStr SHCTX "${BACKMENU}\command" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\" $\"%V$\""
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  DeleteRegKey SHCTX "${FOLDERMENU}"
  DeleteRegKey SHCTX "${BACKMENU}"
!macroend

; Sharp artwork on any display. Windows stretches a bitmap to its control crudely, and
; at 150% the welcome page's image area is not even the same shape as at 100%. So once
; the window is made, the sidebar and header are shrunk smoothly from a drawing at three
; times their size to the exact size of their controls, and loaded as they are. If any
; step fails the images drawn at 100% are left as they were.
!include LogicLib.nsh
!define MUI_CUSTOMFUNCTION_GUIINIT frds.SharpArt
!define MUI_CUSTOMFUNCTION_UNGUIINIT un.frds.SharpArt

!macro FRDS_SHARP_ART UN
; In: $R0 the bitmap to shrink, $R1 x $R2 the size, $R3 the file to write. Out: $R4 1 if written.
Function ${UN}frds.Resample
  StrCpy $R4 0
  System::Call 'user32::LoadImage(p 0, t R0, i 0, i 0, i 0, i 0x2010) p.R5' ; from a file, as a DIB
  ${If} $R5 == 0
    Return
  ${EndIf}
  System::Alloc 32
  Pop $4
  System::Call 'gdi32::GetObject(p R5, i 32, p r4) i.r7'
  System::Call '*$4(i, i .r5, i .r6)'
  System::Free $4
  System::Call '*(i 40, i R1, i R2, &i2 1, &i2 24, i 0, i 0, i 0, i 0, i 0, i 0) p.R6' ; BITMAPINFOHEADER, 24 bits, bottom up
  System::Call 'user32::GetDC(p 0) p.R7'
  System::Call 'gdi32::CreateDIBSection(p R7, p R6, i 0, *p .R8, p 0, i 0) p.R9'
  System::Call 'gdi32::CreateCompatibleDC(p R7) p.r0'
  System::Call 'gdi32::CreateCompatibleDC(p R7) p.r1'
  System::Call 'user32::ReleaseDC(p 0, p R7)'
  ${If} $R9 != 0
  ${AndIf} $7 != 0
    System::Call 'gdi32::SelectObject(p r0, p R5) p.r2'
    System::Call 'gdi32::SelectObject(p r1, p R9) p.r3'
    System::Call 'gdi32::SetStretchBltMode(p r1, i 4)' ; HALFTONE: each pixel the average of those it covers
    System::Call 'gdi32::SetBrushOrgEx(p r1, i 0, i 0, p 0)'
    System::Call 'gdi32::StretchBlt(p r1, i 0, i 0, i R1, i R2, p r0, i 0, i 0, i r5, i r6, i 0xCC0020) i.r7'
    System::Call 'gdi32::GdiFlush()'
    System::Call 'gdi32::SelectObject(p r0, p r2)'
    System::Call 'gdi32::SelectObject(p r1, p r3)'
    ${If} $7 != 0
      ; Rows are padded to 4 bytes.
      IntOp $8 $R1 * 3
      IntOp $8 $8 + 3
      IntOp $8 $8 / 4
      IntOp $8 $8 * 4
      IntOp $8 $8 * $R2
      IntOp $9 $8 + 54
      System::Call '*(&i2 0x4D42, i r9, i 0, i 54) p.r2' ; BITMAPFILEHEADER
      System::Call 'kernel32::CreateFile(t R3, i 0x40000000, i 0, p 0, i 2, i 0x80, p 0) p.r3'
      ${If} $3 != -1
        System::Call 'kernel32::WriteFile(p r3, p r2, i 14, *i .r5, p 0) i.r6'
        System::Call 'kernel32::WriteFile(p r3, p R6, i 40, *i .r5, p 0) i.r7'
        IntOp $6 $6 & $7
        System::Call 'kernel32::WriteFile(p r3, p R8, i r8, *i .r5, p 0) i.r7'
        IntOp $6 $6 & $7
        System::Call 'kernel32::CloseHandle(p r3)'
        ${If} $6 != 0
          StrCpy $R4 1
        ${EndIf}
      ${EndIf}
      System::Free $2
    ${EndIf}
  ${EndIf}
  System::Call 'gdi32::DeleteDC(p r0)'
  System::Call 'gdi32::DeleteDC(p r1)'
  System::Call 'gdi32::DeleteObject(p R9)'
  System::Call 'gdi32::DeleteObject(p R5)'
  System::Free $R6
FunctionEnd

Function ${UN}frds.SharpArt
  !insertmacro FRDS_PUSH_ALL
  InitPluginsDir
  ; The header, on every page but the first and last.
  GetDlgItem $0 $HWNDPARENT 1046
  System::Call '*(i 0, i 0, i 0, i 0) p.r1'
  System::Call 'user32::GetClientRect(p r0, p r1)'
  System::Call '*$1(i, i, i .R1, i .R2)'
  System::Free $1
  ${If} $R1 > 0
  ${AndIf} $R2 > 0
    File "/oname=$PLUGINSDIR\frds-header-300.bmp" "${__FILEDIR__}\nsis-header-300.bmp"
    StrCpy $R0 "$PLUGINSDIR\frds-header-300.bmp"
    StrCpy $R3 "$PLUGINSDIR\frds-header.bmp"
    Call ${UN}frds.Resample
    ${If} $R4 = 1
      SetBrandingImage /IMGID=1046 /RESIZETOFIT "$PLUGINSDIR\frds-header.bmp"
    ${EndIf}
  ${EndIf}
  !if "${UN}" == ""
    ; The welcome and finish pages' image, 109 x 193 of the pages' dialog units, which
    ; they load from modern-wizard.bmp when shown.
    System::Call '*(i 0, i 0, i 109, i 193) p.r1'
    System::Call 'user32::MapDialogRect(p $HWNDPARENT, p r1)'
    System::Call '*$1(i, i, i .R1, i .R2)'
    System::Free $1
    ${If} $R1 > 0
    ${AndIf} $R2 > 0
      File "/oname=$PLUGINSDIR\frds-sidebar-300.bmp" "${__FILEDIR__}\nsis-sidebar-300.bmp"
      StrCpy $R0 "$PLUGINSDIR\frds-sidebar-300.bmp"
      StrCpy $R3 "$PLUGINSDIR\frds-sidebar.bmp"
      Call ${UN}frds.Resample
      ${If} $R4 = 1
        CopyFiles /SILENT "$PLUGINSDIR\frds-sidebar.bmp" "$PLUGINSDIR\modern-wizard.bmp"
      ${EndIf}
    ${EndIf}
  !endif
  !insertmacro FRDS_POP_ALL
FunctionEnd
!macroend

!macro FRDS_PUSH_ALL
  Push $0
  Push $1
  Push $2
  Push $3
  Push $4
  Push $5
  Push $6
  Push $7
  Push $8
  Push $9
  Push $R0
  Push $R1
  Push $R2
  Push $R3
  Push $R4
  Push $R5
  Push $R6
  Push $R7
  Push $R8
  Push $R9
!macroend
!macro FRDS_POP_ALL
  Pop $R9
  Pop $R8
  Pop $R7
  Pop $R6
  Pop $R5
  Pop $R4
  Pop $R3
  Pop $R2
  Pop $R1
  Pop $R0
  Pop $9
  Pop $8
  Pop $7
  Pop $6
  Pop $5
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
!macroend

!insertmacro FRDS_SHARP_ART ""
!insertmacro FRDS_SHARP_ART "un."
