-- Oracle (3-070C): 《風》《風》《ダル》, put Oracle into the Break Zone:
-- Activate all Characters you control.
return {
    activated = {
        cp_cost = { "Wind", "Wind" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            for _, character in ipairs(ctx:all_matching({ scope = "mine" })) do
                character:activate()
            end
        end,
    },
}
