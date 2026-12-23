-- Zalera, the Death Seraph (3-037H, Summon): Break all the dull Forwards of
-- costs 2, 3, 5, 7, 11, and 13 opponent controls.
return {
    on_play = function(ctx)
        local doomed = ctx:all_matching({
            kind = "Forward", scope = "opponent", dull = true, cost = { 2, 3, 5, 7, 11, 13 },
        })
        for _, forward in ipairs(doomed) do forward:destroy() end
    end,
}
