-- Swampmonk (4-041R): 《氷》: Until the end of the turn, Swampmonk also becomes
-- a Forward with 5000 power and "When Swampmonk attacks, choose 1 Forward or
-- Monster. Dull it." You can only use this ability once per turn.
local function dull_one(ctx)
    local target = ctx:choose_target({ any_of = { { kind = "Forward" }, { kind = "Monster" } } })
    if target then target:dull() end
end

return {
    activated = {
        cp_cost = { "Ice" },
        once_per_turn = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:becomes_forward(5000, "end_of_turn")
            if source:is_on_field() then source:grant_trigger("attack", dull_one) end
        end,
    },
}
