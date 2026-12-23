-- Izayoi (3-124R): When Izayoi enters the field, you may play 1 [Job
-- (Ninja)] or [Card Name (Ninja)] of cost 3 or less from your hand onto the
-- field.
-- Illusions 《S》《水》《水》: Choose up to 2 Forwards. They cannot attack or
-- block this turn.
return {
    on_enter = function(ctx)
        ctx:play_from_hand_spec({
            any_of = { { job = "Ninja" }, { name = "Ninja" } }, max_cost = 3, optional = true,
        })
    end,
    activated = {
        cp_cost = { "Water", "Water" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets({ kind = "Forward", count = 2, up_to = true })) do
                target:grant_keyword("Cannot Attack")
                target:grant_keyword("Cannot Block")
            end
        end,
    },
}
