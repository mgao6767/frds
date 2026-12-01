(line_comment) @comment
(block_comment) @comment
(function_definition (signature (call_expression . (identifier) @function)))
(assignment . (call_expression . (identifier) @function))
(assignment . (field_expression (identifier) @column .))
(assignment . (index_expression (vector_expression (quote_expression (identifier) @column) .)))
(assignment . (identifier) @variable)
(for_binding . (identifier) @variable)
