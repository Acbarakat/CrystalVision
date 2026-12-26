-- Scholar (4-008C): 《火》《ダル》, put Scholar into the Break Zone: Choose up to
-- 2 Forwards opponent controls. Deal them 3000 damage.
return {
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local targets = ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })
            for _, target in ipairs(targets) do target:deal_damage(3000) end
        end,
    },
}
