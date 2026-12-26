-- Sage (4-031C): 《氷》《氷》《ダル》, put Sage into the Break Zone: Choose up to
-- 2 Forwards opponent controls. Freeze them.
return {
    activated = {
        cp_cost = { "Ice", "Ice" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local targets = ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })
            for _, target in ipairs(targets) do target:freeze() end
        end,
    },
}
