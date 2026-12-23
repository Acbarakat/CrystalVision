-- Rubicante: When Rubicante attacks, activate all the Forwards opponent
-- controls. Barrier Shift 《S》《Fire》: Name 1 Element. Rubicante cannot be
-- chosen by Summons or abilities of the named Element this turn.
return {
    on_attack = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:activate()
        end
    end,
    activated = {
        cp_cost = { "Fire" },
        special_discard = true,
        on_resolve = function(ctx)
            local element = ctx:choose_element(false)
            local rubicante = ctx:source()
            if rubicante and rubicante:is_on_field() then
                rubicante:unselectable_by_element(element)
            end
        end,
    },
}
