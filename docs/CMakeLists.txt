# Target docs: the code reference as HTML in <build>/docs/html, only if Doxygen is installed.
find_package(Doxygen OPTIONAL_COMPONENTS dot)
if(NOT DOXYGEN_FOUND)
	return()
endif()

set(root "${PROJECT_SOURCE_DIR}")

# Markdown pages, besides the main page.
file(GLOB_RECURSE pages CONFIGURE_DEPENDS RELATIVE "${root}" "${root}/docs/*.md" "${root}/src/*.md" "${root}/tools/*/README.md")
list(SORT pages)

# Doxygen's label of a page or folder: e.g. src/game/core/README.md is md_src_2game_2core_2README.
function(tengen_page_label path prefix out)
	string(REGEX REPLACE "\\.md$" "" path "${path}")
	string(REPLACE "_" "__" path "${path}")
	string(REPLACE "/" "_2" path "${path}")
	set(${out} "${prefix}${path}" PARENT_SCOPE)
endfunction()

# The page tree mirrors the folders: each folder lists its pages, then its subfolders.
# A folder with only a README is not a page of its own, its README takes its place.
set(folders "")
foreach(page IN LISTS pages)
	get_filename_component(folder "${page}" DIRECTORY)
	while(folder)
		list(APPEND folders "${folder}")
		list(APPEND "children_${folder}" "${page}")
		set(page "${folder}")
		get_filename_component(folder "${folder}" DIRECTORY)
	endwhile()
endforeach()
list(REMOVE_DUPLICATES folders)

set(tree "/**\n")
foreach(folder IN LISTS folders)
	list(REMOVE_DUPLICATES "children_${folder}")
	if("${children_${folder}}" STREQUAL "${folder}/README.md")
		continue()
	endif()
	get_filename_component(name "${folder}" NAME)
	tengen_page_label("${folder}" "folder_" label)
	string(APPEND tree "@page ${label} ${name}\n")
	foreach(child IN LISTS "children_${folder}")
		if(child MATCHES "\\.md$")
			tengen_page_label("${child}" "md_" childLabel)
		elseif("${children_${child}}" STREQUAL "${child}/README.md")
			tengen_page_label("${child}/README.md" "md_" childLabel)
		else()
			tengen_page_label("${child}" "folder_" childLabel)
		endif()
		string(APPEND tree "- @subpage ${childLabel}\n")
	endforeach()
	string(APPEND tree "\n")
endforeach()
string(APPEND tree "*/\n")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/pages.dox" "${tree}")

set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(DOXYGEN_USE_MDFILE_AS_MAINPAGE "${root}/README.md")
set(DOXYGEN_EXTRACT_ALL YES)     # Also undocumented symbols.
set(DOXYGEN_EXTRACT_PRIVATE YES) # Developer reference, not only the API.
set(DOXYGEN_EXTRACT_STATIC YES)
set(DOXYGEN_WARNINGS NO)
set(DOXYGEN_WARN_IF_UNDOCUMENTED NO)
set(DOXYGEN_WARN_IF_DOC_ERROR NO)
set(DOXYGEN_WARN_IF_INCOMPLETE_DOC NO)
set(DOXYGEN_QUIET YES)
set(DOXYGEN_UML_LOOK YES)         # Doxygen's own class graphs, to compare with clang-uml.
set(DOXYGEN_IMPLICIT_DIR_DOCS NO) # A README is a page of its own, not hidden in the file tree.
set(DOXYGEN_USE_MATHJAX YES)
set(DOXYGEN_FILTER_PATTERNS "*.md=${root}/scripts/doxygen_math.pl") # GitHub's $ math.
file(GLOB DOXYGEN_IMAGE_PATH LIST_DIRECTORIES true "${root}/src/*/*/docs" "${root}/src/*/*/docs/*") # Images of the READMEs.
list(TRANSFORM pages PREPEND "${root}/")
doxygen_add_docs(docs
	"${root}/README.md"
	"${root}/NOTICES.md"
	${pages}
	"${root}/src"
	"${CMAKE_CURRENT_BINARY_DIR}/pages.dox"
	WORKING_DIRECTORY "${root}" # Page labels are relative to it.
	COMMENT "Generating the code reference with Doxygen"
)
