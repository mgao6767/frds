; "Open with frds" on a folder, and on the empty space inside one, in
; Explorer's context menu (Windows 11: under "Show more options"). The
; folder opens as a project, as when passed on the command line.
!define FOLDERMENU "Software\Classes\Directory\shell\${PRODUCTNAME}"
!define BACKMENU "Software\Classes\Directory\Background\shell\${PRODUCTNAME}"

; Files frds opens are offered under "Open with" in Explorer, and never made frds's by default: a
; type another program opens (a .dta Stata opens, a .csv Excel opens) goes on opening there. Each
; extension lists frds's file type among those that can open it (OpenWithProgids), and frds lists the
; extensions it opens (Applications\frds.exe\SupportedTypes). The list is FRDS_OPEN_WITH_EXTS, kept
; the same as in context-menu.wxs and tauri.conf.json (a test in src-tauri checks).
!include LogicLib.nsh
!define FRDS_PROGID "frds.file"
!define FRDS_APP "Software\Classes\Applications\${MAINBINARYNAME}.exe"

!macro FRDS_OPEN_WITH EXT
  WriteRegStr SHCTX "Software\Classes\.${EXT}\OpenWithProgids" "${FRDS_PROGID}" ""
  WriteRegStr SHCTX "${FRDS_APP}\SupportedTypes" ".${EXT}" ""
!macroend

!macro FRDS_NOT_OPEN_WITH EXT
  DeleteRegValue SHCTX "Software\Classes\.${EXT}\OpenWithProgids" "${FRDS_PROGID}"
  DeleteRegKey /ifempty SHCTX "Software\Classes\.${EXT}\OpenWithProgids"
  DeleteRegKey /ifempty SHCTX "Software\Classes\.${EXT}"
!macroend

; frds 3.2 and earlier made itself the default for some data files (a file type named for the
; format, such as "Stata data"), over the program that opened them before. Where that is still so,
; the program before is put back (or none, so that one installed for every user, such as Stata,
; opens them again), and frds's old file type goes.
!macro FRDS_UNDO_DEFAULT EXT CLASS
  Push $0
  Push $1
  Push $2
  ReadRegStr $0 SHCTX "Software\Classes\.${EXT}" ""
  ReadRegStr $1 SHCTX "Software\Classes\.${EXT}" "${CLASS}_backup"
  ${If} $0 == "${CLASS}"
    ${If} $1 != ""
    ${AndIf} $1 != "${CLASS}"
      WriteRegStr SHCTX "Software\Classes\.${EXT}" "" "$1"
    ${Else}
      DeleteRegValue SHCTX "Software\Classes\.${EXT}" ""
    ${EndIf}
  ${EndIf}
  DeleteRegValue SHCTX "Software\Classes\.${EXT}" "${CLASS}_backup"
  ReadRegStr $2 SHCTX "Software\Classes\${CLASS}\shell\open\command" ""
  ${If} $2 == "$INSTDIR\${MAINBINARYNAME}.exe $\"%1$\""
    DeleteRegKey SHCTX "Software\Classes\${CLASS}"
  ${EndIf}
  Pop $2
  Pop $1
  Pop $0
!macroend

!macro FRDS_FILE_TYPES
  WriteRegStr SHCTX "Software\Classes\${FRDS_PROGID}" "" "File opened with ${PRODUCTNAME}"
  WriteRegStr SHCTX "Software\Classes\${FRDS_PROGID}\DefaultIcon" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\",0"
  WriteRegStr SHCTX "Software\Classes\${FRDS_PROGID}\shell\open\command" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\" $\"%1$\""
  WriteRegStr SHCTX "${FRDS_APP}" "FriendlyAppName" "${PRODUCTNAME}"
  WriteRegStr SHCTX "${FRDS_APP}\shell\open\command" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\" $\"%1$\""
  !insertmacro FRDS_UNDO_DEFAULT "csv" "Delimited data"
  !insertmacro FRDS_UNDO_DEFAULT "tsv" "Delimited data"
  !insertmacro FRDS_UNDO_DEFAULT "parquet" "Parquet data"
  !insertmacro FRDS_UNDO_DEFAULT "dta" "Stata data"
  !insertmacro FRDS_UNDO_DEFAULT "sav" "SPSS data"
  !insertmacro FRDS_UNDO_DEFAULT "zsav" "SPSS data"
  !insertmacro FRDS_UNDO_DEFAULT "sas7bdat" "SAS data"
  !insertmacro FRDS_UNDO_DEFAULT "xpt" "SAS data"
  !insertmacro FRDS_UNDO_DEFAULT "feather" "Feather data"
  !insertmacro FRDS_OPEN_WITH "csv"
  !insertmacro FRDS_OPEN_WITH "tsv"
  !insertmacro FRDS_OPEN_WITH "tab"
  !insertmacro FRDS_OPEN_WITH "parquet"
  !insertmacro FRDS_OPEN_WITH "pq"
  !insertmacro FRDS_OPEN_WITH "dta"
  !insertmacro FRDS_OPEN_WITH "sav"
  !insertmacro FRDS_OPEN_WITH "zsav"
  !insertmacro FRDS_OPEN_WITH "sas7bdat"
  !insertmacro FRDS_OPEN_WITH "xpt"
  !insertmacro FRDS_OPEN_WITH "xport"
  !insertmacro FRDS_OPEN_WITH "xlsx"
  !insertmacro FRDS_OPEN_WITH "xlsm"
  !insertmacro FRDS_OPEN_WITH "xls"
  !insertmacro FRDS_OPEN_WITH "xlsb"
  !insertmacro FRDS_OPEN_WITH "ods"
  !insertmacro FRDS_OPEN_WITH "feather"
  !insertmacro FRDS_OPEN_WITH "arrow"
  !insertmacro FRDS_OPEN_WITH "arrows"
  !insertmacro FRDS_OPEN_WITH "ipc"
  !insertmacro FRDS_OPEN_WITH "rds"
  !insertmacro FRDS_OPEN_WITH "rdata"
  !insertmacro FRDS_OPEN_WITH "rda"
  !insertmacro FRDS_OPEN_WITH "json"
  !insertmacro FRDS_OPEN_WITH "jsonl"
  !insertmacro FRDS_OPEN_WITH "ndjson"
  !insertmacro FRDS_OPEN_WITH "ipynb"
  !insertmacro FRDS_OPEN_WITH "qmd"
  !insertmacro FRDS_OPEN_WITH "rmd"
  !insertmacro FRDS_OPEN_WITH "do"
  !insertmacro FRDS_OPEN_WITH "ado"
  !insertmacro FRDS_OPEN_WITH "r"
  !insertmacro FRDS_OPEN_WITH "py"
  !insertmacro FRDS_OPEN_WITH "sas"
  !insertmacro FRDS_OPEN_WITH "sql"
  !insertmacro FRDS_OPEN_WITH "jl"
  ; Explorer reads the lists again.
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
!macroend

!macro FRDS_NO_FILE_TYPES
  !insertmacro FRDS_NOT_OPEN_WITH "csv"
  !insertmacro FRDS_NOT_OPEN_WITH "tsv"
  !insertmacro FRDS_NOT_OPEN_WITH "tab"
  !insertmacro FRDS_NOT_OPEN_WITH "parquet"
  !insertmacro FRDS_NOT_OPEN_WITH "pq"
  !insertmacro FRDS_NOT_OPEN_WITH "dta"
  !insertmacro FRDS_NOT_OPEN_WITH "sav"
  !insertmacro FRDS_NOT_OPEN_WITH "zsav"
  !insertmacro FRDS_NOT_OPEN_WITH "sas7bdat"
  !insertmacro FRDS_NOT_OPEN_WITH "xpt"
  !insertmacro FRDS_NOT_OPEN_WITH "xport"
  !insertmacro FRDS_NOT_OPEN_WITH "xlsx"
  !insertmacro FRDS_NOT_OPEN_WITH "xlsm"
  !insertmacro FRDS_NOT_OPEN_WITH "xls"
  !insertmacro FRDS_NOT_OPEN_WITH "xlsb"
  !insertmacro FRDS_NOT_OPEN_WITH "ods"
  !insertmacro FRDS_NOT_OPEN_WITH "feather"
  !insertmacro FRDS_NOT_OPEN_WITH "arrow"
  !insertmacro FRDS_NOT_OPEN_WITH "arrows"
  !insertmacro FRDS_NOT_OPEN_WITH "ipc"
  !insertmacro FRDS_NOT_OPEN_WITH "rds"
  !insertmacro FRDS_NOT_OPEN_WITH "rdata"
  !insertmacro FRDS_NOT_OPEN_WITH "rda"
  !insertmacro FRDS_NOT_OPEN_WITH "json"
  !insertmacro FRDS_NOT_OPEN_WITH "jsonl"
  !insertmacro FRDS_NOT_OPEN_WITH "ndjson"
  !insertmacro FRDS_NOT_OPEN_WITH "ipynb"
  !insertmacro FRDS_NOT_OPEN_WITH "qmd"
  !insertmacro FRDS_NOT_OPEN_WITH "rmd"
  !insertmacro FRDS_NOT_OPEN_WITH "do"
  !insertmacro FRDS_NOT_OPEN_WITH "ado"
  !insertmacro FRDS_NOT_OPEN_WITH "r"
  !insertmacro FRDS_NOT_OPEN_WITH "py"
  !insertmacro FRDS_NOT_OPEN_WITH "sas"
  !insertmacro FRDS_NOT_OPEN_WITH "sql"
  !insertmacro FRDS_NOT_OPEN_WITH "jl"
  DeleteRegKey SHCTX "Software\Classes\${FRDS_PROGID}"
  DeleteRegKey SHCTX "${FRDS_APP}"
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
!macroend

; frds as the program that opens data files, when the person asks for it: a box on the welcome page,
; unticked, "Open data files with frds by default". The welcome page is passed over when frds updates
; itself, so an update never changes what opens a file. Where the person has chosen a program for a type
; themselves, Windows keeps that choice from installers: frds is then one of the programs Settings >
; Default apps offers for it (Capabilities, registered below for every install), and that page is opened.
; What opened each type before is kept (frds_backup) and put back when frds is uninstalled.
!include nsDialogs.nsh
Var FrdsDefaultBox
Var FrdsDefault
!define MUI_PAGE_CUSTOMFUNCTION_SHOW frds.WelcomeShow
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE frds.WelcomeLeave
Function frds.WelcomeShow
  ${NSD_CreateCheckbox} 120u 150u 195u 24u "Open data files with ${PRODUCTNAME} by default (Stata, SPSS, SAS, R, Parquet, Arrow and delimited files)"
  Pop $FrdsDefaultBox
  ; The welcome page's white (MUI's colour for it, not yet defined where this file is read).
  SetCtlColors $FrdsDefaultBox "" "FFFFFF"
  ${NSD_SetState} $FrdsDefaultBox ${BST_UNCHECKED}
FunctionEnd
Function frds.WelcomeLeave
  ${NSD_GetState} $FrdsDefaultBox $FrdsDefault
FunctionEnd

!define FRDS_CAPABILITIES "Software\${PRODUCTNAME}\Capabilities"

; Set by FRDS_MAKE_DEFAULT when a type keeps a program the person chose: Settings is opened for them.
Var FrdsChosenElsewhere

!macro FRDS_MAKE_DEFAULT EXT
  Push $0
  Push $1
  ReadRegStr $0 HKCU "Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\.${EXT}\UserChoice" "ProgId"
  ${If} $0 != ""
  ${AndIf} $0 != "${FRDS_PROGID}"
    StrCpy $FrdsChosenElsewhere 1
  ${EndIf}
  ReadRegStr $1 SHCTX "Software\Classes\.${EXT}" ""
  ${If} $1 != "${FRDS_PROGID}"
    WriteRegStr SHCTX "Software\Classes\.${EXT}" "frds_backup" "$1"
    WriteRegStr SHCTX "Software\Classes\.${EXT}" "" "${FRDS_PROGID}"
  ${EndIf}
  Pop $1
  Pop $0
!macroend

!macro FRDS_UNMAKE_DEFAULT EXT
  Push $0
  Push $1
  ReadRegStr $0 SHCTX "Software\Classes\.${EXT}" ""
  ReadRegStr $1 SHCTX "Software\Classes\.${EXT}" "frds_backup"
  ${If} $0 == "${FRDS_PROGID}"
    ${If} $1 != ""
      WriteRegStr SHCTX "Software\Classes\.${EXT}" "" "$1"
    ${Else}
      DeleteRegValue SHCTX "Software\Classes\.${EXT}" ""
    ${EndIf}
  ${EndIf}
  DeleteRegValue SHCTX "Software\Classes\.${EXT}" "frds_backup"
  Pop $1
  Pop $0
!macroend

!macro FRDS_DEFAULTS
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}" "ApplicationName" "${PRODUCTNAME}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}" "ApplicationDescription" "Browse a research project's datasets, code and papers."
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".csv" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".tsv" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".tab" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".parquet" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".pq" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".dta" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".sav" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".zsav" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".sas7bdat" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".xpt" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".xport" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".feather" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".arrow" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".arrows" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".ipc" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".rds" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".rdata" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".rda" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".jsonl" "${FRDS_PROGID}"
  WriteRegStr SHCTX "${FRDS_CAPABILITIES}\FileAssociations" ".ndjson" "${FRDS_PROGID}"
  WriteRegStr SHCTX "Software\RegisteredApplications" "${PRODUCTNAME}" "${FRDS_CAPABILITIES}"
  ${If} $FrdsDefault == ${BST_CHECKED}
    StrCpy $FrdsChosenElsewhere 0
    !insertmacro FRDS_MAKE_DEFAULT "csv"
    !insertmacro FRDS_MAKE_DEFAULT "tsv"
    !insertmacro FRDS_MAKE_DEFAULT "tab"
    !insertmacro FRDS_MAKE_DEFAULT "parquet"
    !insertmacro FRDS_MAKE_DEFAULT "pq"
    !insertmacro FRDS_MAKE_DEFAULT "dta"
    !insertmacro FRDS_MAKE_DEFAULT "sav"
    !insertmacro FRDS_MAKE_DEFAULT "zsav"
    !insertmacro FRDS_MAKE_DEFAULT "sas7bdat"
    !insertmacro FRDS_MAKE_DEFAULT "xpt"
    !insertmacro FRDS_MAKE_DEFAULT "xport"
    !insertmacro FRDS_MAKE_DEFAULT "feather"
    !insertmacro FRDS_MAKE_DEFAULT "arrow"
    !insertmacro FRDS_MAKE_DEFAULT "arrows"
    !insertmacro FRDS_MAKE_DEFAULT "ipc"
    !insertmacro FRDS_MAKE_DEFAULT "rds"
    !insertmacro FRDS_MAKE_DEFAULT "rdata"
    !insertmacro FRDS_MAKE_DEFAULT "rda"
    !insertmacro FRDS_MAKE_DEFAULT "jsonl"
    !insertmacro FRDS_MAKE_DEFAULT "ndjson"
    System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
    ${If} $FrdsChosenElsewhere == 1
      ExecShell "open" "ms-settings:defaultapps?registeredAppUser=${PRODUCTNAME}"
    ${EndIf}
  ${EndIf}
!macroend

!macro FRDS_NO_DEFAULTS
  !insertmacro FRDS_UNMAKE_DEFAULT "csv"
  !insertmacro FRDS_UNMAKE_DEFAULT "tsv"
  !insertmacro FRDS_UNMAKE_DEFAULT "tab"
  !insertmacro FRDS_UNMAKE_DEFAULT "parquet"
  !insertmacro FRDS_UNMAKE_DEFAULT "pq"
  !insertmacro FRDS_UNMAKE_DEFAULT "dta"
  !insertmacro FRDS_UNMAKE_DEFAULT "sav"
  !insertmacro FRDS_UNMAKE_DEFAULT "zsav"
  !insertmacro FRDS_UNMAKE_DEFAULT "sas7bdat"
  !insertmacro FRDS_UNMAKE_DEFAULT "xpt"
  !insertmacro FRDS_UNMAKE_DEFAULT "xport"
  !insertmacro FRDS_UNMAKE_DEFAULT "feather"
  !insertmacro FRDS_UNMAKE_DEFAULT "arrow"
  !insertmacro FRDS_UNMAKE_DEFAULT "arrows"
  !insertmacro FRDS_UNMAKE_DEFAULT "ipc"
  !insertmacro FRDS_UNMAKE_DEFAULT "rds"
  !insertmacro FRDS_UNMAKE_DEFAULT "rdata"
  !insertmacro FRDS_UNMAKE_DEFAULT "rda"
  !insertmacro FRDS_UNMAKE_DEFAULT "jsonl"
  !insertmacro FRDS_UNMAKE_DEFAULT "ndjson"
  DeleteRegValue SHCTX "Software\RegisteredApplications" "${PRODUCTNAME}"
  DeleteRegKey SHCTX "Software\${PRODUCTNAME}\Capabilities"
!macroend

; FRDS_DEFAULT_EXTS: csv tsv tab parquet pq dta sav zsav sas7bdat xpt xport feather arrow arrows ipc rds rdata rda jsonl ndjson

; FRDS_OPEN_WITH_EXTS: csv tsv tab parquet pq dta sav zsav sas7bdat xpt xport xlsx xlsm xls xlsb ods feather arrow arrows ipc rds rdata rda json jsonl ndjson ipynb qmd rmd do ado r py sas sql jl

!macro NSIS_HOOK_POSTINSTALL
  WriteRegStr SHCTX "${FOLDERMENU}" "" "Open with ${PRODUCTNAME}"
  WriteRegStr SHCTX "${FOLDERMENU}" "Icon" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\""
  WriteRegStr SHCTX "${FOLDERMENU}\command" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\" $\"%1$\""
  WriteRegStr SHCTX "${BACKMENU}" "" "Open with ${PRODUCTNAME}"
  WriteRegStr SHCTX "${BACKMENU}" "Icon" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\""
  WriteRegStr SHCTX "${BACKMENU}\command" "" "$\"$INSTDIR\${MAINBINARYNAME}.exe$\" $\"%V$\""
  !insertmacro FRDS_FILE_TYPES
  !insertmacro FRDS_DEFAULTS
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  DeleteRegKey SHCTX "${FOLDERMENU}"
  DeleteRegKey SHCTX "${BACKMENU}"
  !insertmacro FRDS_NO_DEFAULTS
  !insertmacro FRDS_NO_FILE_TYPES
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
