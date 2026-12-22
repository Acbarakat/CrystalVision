-- Leblanc: Brave (printed). 《Dull》, put 1 [Card Name (Ormi)] or 1
-- [Card Name (Logos)] into the Break Zone: Leblanc cannot be broken this turn.
return {
    activated = {
        dull_source = true,
        sacrifice_named = { "Ormi", "Logos" },
        on_resolve = function(ctx)
            local leblanc = ctx:source()
            if leblanc and leblanc:is_on_field() then leblanc:prevent_break() end
        end,
    },
}
