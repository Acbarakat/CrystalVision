-- Exodus, the Judge-Sal (3-112H, Summon): Select 1 number. Your opponent
-- selects 1 number. Break all Forwards of cost equal to either number.
return {
    on_play = function(ctx)
        local mine = ctx:select_number("mine")
        local theirs = ctx:select_number("opponent")
        local doomed = ctx:all_matching({ kind = "Forward", scope = "all", cost = { mine, theirs } })
        for _, forward in ipairs(doomed) do forward:destroy() end
    end,
}
