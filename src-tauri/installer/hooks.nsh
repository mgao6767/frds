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
