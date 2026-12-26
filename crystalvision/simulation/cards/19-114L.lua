-- Cloud (19-114L): The cost required to cast Cloud is reduced by 2 for each
-- card you have cast this turn (it cannot become 1 or less).
-- When Cloud enters the field, choose up to 1 Forward of cost 4 or less and up
-- to 1 Forward of cost 5 or more. Break them.
-- (Card Elements: Wind/Lightning)
-- BLOCKED (not scripted): "The cost required to cast Cloud is reduced by 2 for
-- each card you have cast this turn (it cannot become 1 or less)." (needs a
-- cost reduction scaled by this turn's cast count)
return {
    on_enter = function(ctx)
        local small = ctx:choose_targets({ kind = "Forward", max_cost = 4, up_to = true })
        local large = ctx:choose_targets({ kind = "Forward", min_cost = 5, up_to = true })
        if small[1] then small[1]:destroy() end
        if large[1] then large[1]:destroy() end
    end,
}
