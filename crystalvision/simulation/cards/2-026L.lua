-- Vayne: The Forwards of cost 5 or more opponent controls won't activate at
-- the controller's Active Phase. When Vayne enters the field, dull all the
-- Forwards of cost 5 or more opponent controls.
-- Force of Will 《S》《Ice》《Ice》: Freeze all the Forwards opponent controls.
return {
    opponent_no_activate = { kind = "Forward", min_cost = 5 },
    on_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent", min_cost = 5 })) do
            forward:dull()
        end
    end,
    activated = {
        cp_cost = { "Ice", "Ice" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:freeze()
            end
        end,
    },
}
